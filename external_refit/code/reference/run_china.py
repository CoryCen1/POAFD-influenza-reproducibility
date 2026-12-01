"""Isolated paper-input, target-year split multi-year diagnostic. No old output writes."""
from pathlib import Path
import sys, json, hashlib, time, platform
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
PKG=HERE
DATA=PKG/'data/corrections/rawdata_official_3_corrections_v1_20261028.xlsx'
CACHE=PKG/'data/model_features/cache_cnicR1_N35'
FALLBACK_CACHE = None
OUT=HERE/'china_corrected_90fits'
DATA_SHA256 = 'd64d0708272806673823eff109b4c729616d737ec86e59a8cce8ba857224bb26'
DATASET_REVISION = 'cnic_corrections_r1_20261028'
sys.path.insert(0,str(PKG/'code/retrained'))
from original_runtime import load_original, SOURCE
from paper_protocol import paper_train_once

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_json(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def csv(name,rows):pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding='utf-8-sig')
def now():return datetime.now().astimezone().isoformat(timespec='seconds')
def metrics(y,p):
    e=p-y
    return dict(n=len(y),rmse=float(np.sqrt(np.mean(e*e))),mae=float(np.mean(np.abs(e))),r2=float(1-np.sum(e*e)/np.sum((y-y.mean())**2)),pearson_r=float(np.corrcoef(y,p)[0,1]))

class FrozenCache:
    def __init__(self):
        self.mem={};manifest=[]
        for region in ['ILI% N','ILI% S']:
            for origin in range(51,781):
                name = f"{region.replace('%','pct').replace(' ','_')}_{origin}_seqlen52.npy"
                p = CACHE / name
                if FALLBACK_CACHE is not None and not p.is_file():
                    p = FALLBACK_CACHE / name
                a=np.load(p,allow_pickle=False)
                assert a.shape==(52,6) and np.isfinite(a).all() and np.any(a!=0)
                self.mem[(region,origin)]=a
                manifest.append({'name':p.name,'sha256':sha(p),'region':region,'origin':origin})
        csv('cache_manifest.csv',manifest)
        self.manifest_sha256=sha(OUT/'cache_manifest.csv')
    def get(self,r,o):return self.mem[(r,int(o))]
    def put(self,*a):raise RuntimeError('No feature generation allowed in fitted experiment')

class Cache:
    def __init__(self,arrays):self.mem=arrays
    def get(self,r,o):return self.mem[(r,int(o))]
    def put(self,*a):raise RuntimeError('Read-only feature cache')

class RawTransformer(nn.Module):
    def __init__(self):
        super().__init__();d=64
        self.in_proj=nn.Linear(1,d)
        self.pos=nn.Parameter(torch.randn(1,52,d))
        self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=d,nhead=4,dim_feedforward=128,dropout=.1,batch_first=True),num_layers=2)
        self.head=nn.Linear(d*52,1)
    def forward(self,x):return self.head(self.enc(self.in_proj(x)+self.pos).flatten(1))

def main():
    sys.stdout.reconfigure(encoding='utf-8',line_buffering=True)
    if OUT.exists():raise FileExistsError('Refuse to overwrite experiment directory '+str(OUT))
    OUT.mkdir();(OUT/'logs').mkdir();(OUT/'weights').mkdir()
    start=time.time();started=now()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    assert device=='cuda','Use a bounded pilot on CPU instead of silently starting 90 CPU fits'
    df=pd.read_excel(DATA).sort_values(['year','week']).reset_index(drop=True)
    assert sha(DATA) == DATA_SHA256
    assert len(df)==782 and np.isfinite(df[['ILI% N','ILI% S']].to_numpy(float)).all()
    original=load_original(device);poafd_model=original.TransformerIF6;train=paper_train_once(original)
    frozen=FrozenCache()
    # Independent fresh computations at correction-affected and holdout-era origins.
    checks=[]
    for region in ['ILI% N','ILI% S']:
        raw=df[region].to_numpy(float)
        for o in [472,473,522,573,677,729]:
            fresh=original.compute_if6_full(raw[o-51:o+1]);cached=frozen.get(region,o)
            delta=float(np.max(np.abs(fresh-cached)))
            assert np.allclose(fresh,cached,rtol=1e-9,atol=1e-9),(region,o,delta)
            checks.append(dict(region=region,origin=o,max_abs_diff=delta,passed=True))
    write_json(OUT/'fresh_cache_sample_checks.json',checks)
    config=dict(status='running',diagnostic_only=True,dataset_revision=DATASET_REVISION,data_path=str(DATA),data_sha256=sha(DATA),runner_sha256=sha(__file__),original_source_sha256=sha(SOURCE),protocol_source_sha256=sha(PKG/'code/retrained/paper_protocol.py'),cache_manifest_sha256=frozen.manifest_sha256,test_years=[2023,2024,2025],regions=['ILI% N','ILI% S'],algorithms=['IF+Energy','Energy-only','RawTransformer'],seeds=list(range(2026,2031)),model_count=90,input_weeks=52,horizon_weeks=1,epochs_max=120,early_stopping_patience=15,optimizer='Adam lr=0.001; CosineAnnealingLR T_max=120 eta_min=1e-6',normalization='per-fold training-window weighted zscore, ddof=0, no validation/test moments',training_rule='target year < test_year-1',validation_rule='target year == test_year-1',test_rule='target year == test_year',selection='lowest validation delta MSE checkpoint for each seed; all five seed results retained; no test-based selection',benchmark_scope='one-step rolling with observed past weeks; not recursive multi-step or historical paper reproduction',started_at=started,device=device,gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),python=sys.version,platform=platform.platform())
    write_json(OUT/'config.json',config)
    all_metrics=[];preds=[];folds=[];runs=[];scalers=[]
    for year in [2023,2024,2025]:
        original.TEST_YEAR=year
        tr=[int(i)-1 for i in df.index[(df.year<year-1)&(df.index>=52)]]
        va=[int(i)-1 for i in df.index[df.year==year-1]]
        te=[int(i)-1 for i in df.index[df.year==year]]
        assert not (set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
        assert max(o+1 for o in tr)<min(o+1 for o in va)
        assert max(o+1 for o in va)<min(o+1 for o in te)
        assert all(int(df.iloc[o+1].year)<year-1 for o in tr)
        assert all(int(df.iloc[o+1].year)==year-1 for o in va)
        assert all(int(df.iloc[o+1].year)==year for o in te)
        folds.append(dict(test_year=year,n_train=len(tr),n_validation=len(va),n_test=len(te),train_last_target_idx=tr[-1]+1,validation_first_target_idx=va[0]+1,validation_last_target_idx=va[-1]+1,test_first_target_idx=te[0]+1,train_validation_test_disjoint=True,target_year_assertions_passed=True))
        csv('fold_assertions.csv',folds)
        maxlabel=int(df.index[df.year<year].max())
        for region in ['ILI% N','ILI% S']:
            y=df[region].to_numpy(float)
            windows=np.stack([frozen.get(region,o) for o in tr]);flat=windows.reshape(-1,6)
            mean=flat.mean(0);std=flat.std(0);scale=np.where(std<1e-12,1.,std)
            p_cache=Cache({(region,o):(frozen.get(region,o)-mean)/scale for o in range(51,te[-1]+1)})
            raw_windows=np.stack([y[o-51:o+1] for o in tr]);rm=float(raw_windows.mean());rs=float(raw_windows.std());rs=1. if rs<1e-12 else rs
            r_cache=Cache({(region,o):((y[o-51:o+1]-rm)/rs).reshape(52,1) for o in range(51,te[-1]+1)})
            scalers.append(dict(test_year=year,region=region,fit_origins=tr,fit_target_year_max=year-2,poafd_mean=mean.tolist(),poafd_scale=scale.tolist(),raw_mean=rm,raw_scale=rs,all_scaler_origins_in_training=True))
            write_json(OUT/'scalers.json',scalers)
            for algorithm,zero,cache,modelclass in [('IF+Energy',[],p_cache,poafd_model),('Energy-only',[0,1,2],p_cache,poafd_model),('RawTransformer',[],r_cache,RawTransformer)]:
                original.TransformerIF6=modelclass
                for seed in range(2026,2031):
                    original.seed_everything(seed);begin=time.time()
                    model,tl,vl,stopped,ti,vi=train(df,region,maxlabel,cache,zero)
                    assert ti==tr and vi==va,(year,region,algorithm,'unexpected split')
                    runid=f"{year}_{region.replace('%','pct').replace(' ','_')}_{algorithm.replace('+','_').replace('-','_')}_seed{seed}"
                    best=int(np.argmin(vl))+1
                    torch.save(dict(state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},test_year=year,region=region,algorithm=algorithm,seed=seed,best_epoch=best,train_origins=tr,validation_origins=va,data_sha256=sha(DATA),runner_sha256=sha(__file__)),OUT/'weights'/(runid+'.pt'))
                    pd.DataFrame(dict(epoch=np.arange(1,len(tl)+1),train_delta_mse=tl,validation_delta_mse=vl)).to_csv(OUT/'logs'/(runid+'.csv'),index=False)
                    for split,origins in [('validation',va),('test',te)]:
                        result=original.evaluate_on_origins(model,y,region,origins,cache,zero);true,pred=result[-2:]
                        all_metrics.append(dict(test_year=year,region=region,algorithm=algorithm,seed=seed,split=split,best_epoch=best,stopped_epoch=stopped,**metrics(true,pred)))
                        preds.extend(dict(test_year=year,region=region,algorithm=algorithm,seed=seed,split=split,origin_idx=o,target_idx=o+1,year=int(df.iloc[o+1].year),week=int(df.iloc[o+1].week),y_true=float(a),y_pred=float(b)) for o,a,b in zip(origins,true,pred))
                    run=dict(runid=runid,test_year=year,region=region,algorithm=algorithm,seed=seed,best_epoch=best,stopped_epoch=stopped,minimum_validation_delta_mse=float(min(vl)),elapsed_seconds=time.time()-begin,completed_at=now())
                    runs.append(run)
                    with (OUT/'run_log.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(run,ensure_ascii=False)+'\n')
                    csv('metrics.csv',all_metrics);csv('predictions.csv',preds)
                    print(json.dumps(dict(completed=len(runs),total=90,**run),ensure_ascii=False),flush=True)
                    write_json(OUT/'progress.json',dict(status='running',completed=len(runs),total=90,elapsed_seconds=time.time()-start,last_run=runid))
    metric_df=pd.DataFrame(all_metrics)
    summary=metric_df.groupby(['test_year','region','algorithm','split']).agg(n_seeds=('seed','size'),rmse_mean=('rmse','mean'),rmse_std=('rmse',lambda x:x.std(ddof=0)),mae_mean=('mae','mean'),mae_std=('mae',lambda x:x.std(ddof=0)),r2_mean=('r2','mean'),r2_std=('r2',lambda x:x.std(ddof=0)),pearson_r_mean=('pearson_r','mean'),pearson_r_std=('pearson_r',lambda x:x.std(ddof=0))).reset_index()
    summary.to_csv(OUT/'summary.csv',index=False,encoding='utf-8-sig')
    config.update(status='completed',completed_at=now(),elapsed_seconds=time.time()-start,completed_models=len(runs),metric_rows=len(all_metrics),prediction_rows=len(preds),all_fold_assertions_passed=True)
    write_json(OUT/'report.json',config);write_json(OUT/'progress.json',dict(status='completed',completed=90,total=90,elapsed_seconds=time.time()-start))
    print(json.dumps(dict(status='completed',elapsed_seconds=time.time()-start,models=len(runs)),ensure_ascii=False))

if __name__=='__main__':main()
