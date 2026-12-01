"""Locked five-setting validation-only selection and paired evaluation."""
from collections import Counter
import hashlib
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
WORK = OUT.parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else WORK.parent
REFERENCE = 'K35_f4'
SETTINGS = (REFERENCE, 'K25_f4', 'K45_f4', 'K35_f3', 'K35_f5')
MODELS = ('IF+Energy', 'Energy-only')
RAW = 'RawTransformer'
SEEDS = (2026, 2027, 2028, 2029, 2030)
VERSIONS = ('corrected', 'snapshot')
YEARS = (2023, 2024, 2025)
REGIONS = ('ILI% N','ILI% S')
LENGTHS=(4,8,13)
N_DRAWS=12000
TOL=1e-12
COLUMNS=('test_year','region','algorithm','seed','split','origin_idx','target_idx','year','week','y_true','y_pred')
METRIC_NAMES=('rmse','mae')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(e):
    return np.sqrt(np.mean(np.square(e),axis=-2)).mean(axis=-1),np.mean(np.abs(e),axis=(-2,-1))


def draw_indices(length):
    rng=np.random.default_rng(20261125+length)
    start=rng.integers(0,52-length+1,size=(N_DRAWS,(52+length-1)//length))
    return (start[...,None]+np.arange(length)).reshape(N_DRAWS,-1)[:,:52]


def close(a,b):
    np.testing.assert_allclose(a,b,atol=TOL,rtol=0)


def cv_matrix(rows, y, year):
    assert rows['year'].eq(year).all() and len(rows)==260
    spot=rows[['week','origin_idx','target_idx']].drop_duplicates().sort_values('week')
    np.testing.assert_array_equal(spot.week,np.arange(1,53))
    np.testing.assert_array_equal(spot.origin_idx.to_numpy()+1,spot.target_idx.to_numpy())
    np.testing.assert_array_equal(np.diff(spot.target_idx),np.ones(51))
    np.testing.assert_array_equal(y.iloc[spot.target_idx][['year','week']].to_numpy(),
                                  np.column_stack((np.repeat(year,52),spot.week)))
    pred=rows.pivot(index='week',columns='seed',values='y_pred')
    obs=rows.pivot(index='week',columns='seed',values='y_true')
    assert tuple(obs.columns)==tuple(pred.columns)==SEEDS
    actual=y.iloc[spot.target_idx]['obs'].to_numpy()
    close(obs.to_numpy(),np.repeat(actual[:,None],5,axis=1))
    forecast=pred.to_numpy()
    assert np.isfinite(forecast).all()
    error=actual[:,None]-forecast
    return error, (actual-y.iloc[spot.origin_idx]['obs'].to_numpy())[:,None]


def load(source,vid,config,count,files):
    files[source.as_posix()]=sha(source)
    rows=pd.read_csv(source,encoding='utf-8-sig')
    assert len(rows)==count and set(COLUMNS)<=set(rows), (source,len(rows))
    if 'version' in rows:
        assert rows.version.eq(vid).all()
    if 'config' in rows:
        assert rows.config.eq(config).all()
    return rows.loc[:,list(COLUMNS)].assign(version=vid,config=config)


def decisions(rows):
    verdict={}
    for version in VERSIONS:
        sub=[r for r in rows if r['version']==version and r['algorithm']=='IF+Energy']
        assert len(sub)==6
        rmse_better=sum(r['rmse_selected']<r['rmse_reference']-TOL for r in sub)
        rmse_tied=sum(abs(r['rmse_selected']-r['rmse_reference'])<=TOL for r in sub)
        mae_diff=float(np.mean([r['mae_selected']-r['mae_reference'] for r in sub]))
        rmse_diff=float(np.mean([r['rmse_selected']-r['rmse_reference'] for r in sub]))
        p_before=sum(r['rmse_reference']<r['rmse_persistence']-TOL for r in sub)
        p_after=sum(r['rmse_selected']<r['rmse_persistence']-TOL for r in sub)
        verdict[version]=dict(rmse_better=rmse_better,rmse_same=rmse_tied,rmse_worse=6-rmse_better-rmse_tied,
                              mean_rmse_difference=rmse_diff,mean_mae_difference=mae_diff,
                              persistence_wins_reference=p_before,persistence_wins_selected=p_after,
                              selected_settings=dict(Counter(r['selected_config'] for r in sub)))
    assert verdict['corrected']['persistence_wins_reference']==3
    eligible=all(r['rmse_better']>=4 and r['mean_mae_difference']<=TOL for r in verdict.values())
    eligible=eligible and verdict['corrected']['persistence_wins_selected']>3
    return {'eligible_for_independent_confirmation':eligible,**verdict}


def main():
    data=ROOT/'results' if (ROOT/'results/china_learning_predictions.csv').is_file() else ROOT/'data'
    hashes={}
    merged=[]
    for version in VERSIONS:
        suffix='' if version=='corrected' else 'snapshot_'
        merged.append(load(data/f'china_{suffix}learning_predictions.csv',version,REFERENCE,9360,hashes))
        for setting in SETTINGS[1:]:
            path=WORK/'train'/version/setting/'predictions.csv'
            merged.append(load(path,version,setting,6240,hashes))
    forecasts=pd.concat(merged,ignore_index=True)
    key=['version','test_year','region','algorithm','config','split']
    assert not forecasts.duplicated(key+['week','seed']).any()
    naive_file=data/'china_naive_predictions.csv'
    hashes[naive_file.as_posix()]=sha(naive_file)
    naive=pd.read_csv(naive_file,encoding='utf-8-sig').query("algorithm == 'Persistence'")
    assert len(naive)==312
    data_by_version={}
    for version,file in [('corrected','corrected_rawdata.xlsx'),('snapshot','historical_rawdata.xlsx')]:
        p=ROOT/'review_code/assets'/file
        hashes[p.as_posix()]=sha(p)
        source=pd.read_excel(p).reset_index(drop=True)
        pd.testing.assert_frame_equal(source,source.sort_values(['year','week']).reset_index(drop=True))
        data_by_version[version]=source
    prepared={}
    for (version,fold,region,model,config,split),rows in forecasts.groupby(key,sort=False):
        source=data_by_version[version][['year','week',region]].rename(columns={region:'obs'})
        prepared[(version,fold,region,model,config,split)]=cv_matrix(rows,source,fold-(split=='validation'))
    p_draw={l:draw_indices(l) for l in LENGTHS}
    selected={}

    # Resolve every candidate using the validation records before materializing test summaries.
    for version in VERSIONS:
        for yr in YEARS:
            for region in REGIONS:
                for model in MODELS:
                    k=version,yr,region,model
                    scores=[float(metrics(prepared[k+(candidate,'validation')][0])[0]) for candidate in SETTINGS]
                    winner=next(i for i,v in enumerate(scores) if v<=min(scores)+TOL)
                    selected[k]=SETTINGS[winner]

    grid,summary,pairs=[],[],[]
    for k,chosen in selected.items():
        version,year,region,model=k
        base=dict(version=version,year=year,region=region,algorithm=model)
        test={}
        for config in SETTINGS:
            validation=metrics(prepared[k+(config,'validation')][0])
            error,persist=prepared[k+(config,'test')]
            stored=naive.loc[(naive.test_year.eq(year)) & (naive.region.eq(region))].sort_values('week')
            close(persist[:,0],stored.y_true-stored.y_pred)
            test[config]=metrics(error)
            grid.append(dict(**base,config=config,validation_rmse=float(validation[0]),
                             validation_mae=float(validation[1]),test_rmse=float(test[config][0]),
                             test_mae=float(test[config][1])))
        error,persist=prepared[k+(chosen,'test')]
        reference=prepared[k+(REFERENCE,'test')][0]
        raw=prepared[(version,year,region,RAW,REFERENCE,'test')][0]
        p_metric,r_metric=metrics(persist),metrics(raw)
        chosen_rmse=metrics(prepared[k+(chosen,'validation')][0])[0]
        summary.append(dict(**base,selected_config=chosen,validation_rmse=float(chosen_rmse),
                             **{f'{name}_{kind}':float(v) for name,index in zip(METRIC_NAMES,range(2))
                                for kind,v in [('selected',test[chosen][index]),('reference',test[REFERENCE][index]),
                                               ('persistence',p_metric[index]),('raw',r_metric[index])]}))
        for label,ref in [('selected-reference',reference),('selected-persistence',persist)]:
            delta=np.array(metrics(error))-np.array(metrics(ref))
            for length,idx in p_draw.items():
                values=np.array(metrics(error[idx]))-np.array(metrics(ref[idx]))
                lo,hi=np.quantile(values,(.025,.975),axis=1)
                effect={name:[0. if abs(v)<=TOL else float(v) for v in (delta[i],lo[i],hi[i])]
                        for i,name in enumerate(METRIC_NAMES)}
                pairs.append(dict(**base,comparison=label,length=length,**effect))

    assert len(grid)==120 and len(summary)==24 and len(pairs)==144
    assert all(sha(Path(k))==v for k,v in hashes.items())
    out=dict(grid=grid,selected=summary,intervals=pairs,decision=decisions(summary),source_sha256=hashes)
    holding=OUT/'sweep-results.tmp'
    holding.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    holding.replace(OUT/'sweep-results.json')
    pd.DataFrame(grid).to_csv(OUT/'candidate_scores.csv',encoding='utf-8-sig',index=False)
    pd.DataFrame(summary).to_csv(OUT/'validation_selected.csv',encoding='utf-8-sig',index=False)
    flat=[{**{k:v for k,v in r.items() if k not in METRIC_NAMES},
           **{metric+'_'+name:v for metric in METRIC_NAMES for name,v in zip(('delta','lo','hi'),r[metric])}}
          for r in pairs]
    pd.DataFrame(flat).to_csv(OUT/'paired_intervals.csv',encoding='utf-8-sig',index=False)
    print(json.dumps(out['decision'],indent=2))

if __name__=='__main__':
    main()
