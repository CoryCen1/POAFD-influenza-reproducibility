"""Serial GPU follow-through using the audited fixed-52 training control flow.

Read-only source/input/caches; all checkpoints, logs and predictions are new.
"""
from pathlib import Path
import sys,json,time,hashlib,argparse,platform
from datetime import datetime
import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
PKG=WORK/'reproduction'
STAGE=WORK/'archived_training_reference'
CORRECTED_REFERENCE=PKG/'china_corrected_90fits'
SNAPSHOT_REFERENCE=PKG/'china_snapshot_90fits'
FEATURES=HERE.parent/'features'
DATA={'corrected':PKG/'data/corrections/rawdata_official_3_corrections_v1_20261028.xlsx','snapshot':WORK/'review_code/assets/historical_rawdata.xlsx'}
EXPECTED={'corrected':'d64d0708272806673823eff109b4c729616d737ec86e59a8cce8ba857224bb26','snapshot':'70e90790b7d03d3baa2a29447b1e95e01af6db2e7f0e011b73e586ef9eaaf95e'}
REVISION={'corrected':'cnic_corrections_r1_20261028','snapshot':'archived_paper_input_unchanged'}
CONFIGS={'K25_f4':(25,4.),'K45_f4':(45,4.),'K35_f3':(35,3.),'K35_f5':(35,5.)}
PRED_COLS=['version','config','test_year','region','algorithm','seed','split','origin_idx','target_idx','year','week','y_true','y_pred']
sys.path.insert(0,str(PKG/'code/retrained'))
from original_runtime import load_original,SOURCE
from paper_protocol import paper_train_once

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stamp():return datetime.now().astimezone().isoformat(timespec='seconds')
def write_json(p,value):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_name(p.name+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temp.replace(p)
def write_csv(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_name(p.name+'.tmp')
 (rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)).to_csv(temp,index=False,encoding='utf-8-sig');temp.replace(p)
def metric(y,p):
 e=p-y
 return dict(n=len(y),rmse=float(np.sqrt(np.mean(e*e))),mae=float(np.mean(np.abs(e))),r2=float(1-np.sum(e*e)/np.sum((y-y.mean())**2)),pearson_r=float(np.corrcoef(y,p)[0,1]))
def summarize(m):
 return m.groupby(['version','config','test_year','region','algorithm','split']).agg(n_seeds=('seed','size'),**{x+'_'+s:(x,'mean' if s=='mean' else lambda a:a.std(ddof=0)) for x in ['rmse','mae','r2','pearson_r'] for s in ['mean','std']}).reset_index()
def fold(df,year):
 tr=[int(i)-1 for i in df.index[(df.year<year-1)&(df.index>=52)]];va=[int(i)-1 for i in df.index[df.year==year-1]];te=[int(i)-1 for i in df.index[df.year==year]]
 assert not(set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
 assert max(o+1 for o in tr)<min(o+1 for o in va) and max(o+1 for o in va)<min(o+1 for o in te)
 assert all(df.iloc[o+1].year<year-1 for o in tr) and all(df.iloc[o+1].year==year-1 for o in va) and all(df.iloc[o+1].year==year for o in te)
 return tr,va,te
class Cache:
 def __init__(self,mem):self.mem=mem
 def get(self,r,o):return self.mem[(r,int(o))]
 def put(self,*a):raise RuntimeError('Frozen read-only feature cache')
def load_cache(folder,regions):
 mem={};manifest=[]
 for region in regions:
  for o in range(51,781):
   p=folder/f"{region.replace('%','pct').replace(' ','_')}_{o}_seqlen52.npy";a=np.load(p,allow_pickle=False)
   assert a.shape==(52,6) and a.dtype==np.float64 and np.isfinite(a).all() and np.any(a!=0),(p,a.shape)
   mem[(region,o)]=a;manifest.append(dict(region=region,origin_idx=o,path=str(p),sha256=sha(p)))
 return Cache(mem),manifest
def scaled(cache,region,tr,end):
 a=np.stack([cache.get(region,o) for o in tr]).reshape(-1,6);mean=a.mean(0);std=a.std(0);scale=np.where(std<1e-12,1.,std)
 return Cache({(region,o):(cache.get(region,o)-mean)/scale for o in range(51,end+1)}),dict(mean=mean.tolist(),scale=scale.tolist(),raw_std=std.tolist(),fit_origins=tr,fit_target_max=tr[-1]+1,ddof=0,weighted_occurrences=len(tr)*52)
def aggregate():
 allp=[];allm=[]
 for version in ['corrected','snapshot']:
  for config in ['K35_f4',*CONFIGS]:
   d=HERE/version/config
   if (d/'predictions.csv').exists():allp.append(pd.read_csv(d/'predictions.csv'))
   if (d/'metrics.csv').exists():allm.append(pd.read_csv(d/'metrics.csv'))
 if allp:write_csv(HERE/'all_predictions.csv',pd.concat(allp,ignore_index=True)[PRED_COLS])
 if allm:write_csv(HERE/'all_metrics.csv',pd.concat(allm,ignore_index=True))
def preflight(dfs):
 out=HERE/'preflight';out.mkdir(exist_ok=True)
 if (out/'report.json').exists():
  old=json.loads((out/'report.json').read_text(encoding='utf-8'));assert old['status']=='PASS';return
 ref=json.loads((CORRECTED_REFERENCE/'report.json').read_text(encoding='utf-8'))
 assert sha(SOURCE)==ref['original_source_sha256'] and sha(PKG/'code/retrained/paper_protocol.py')==ref['protocol_source_sha256']
 # Stage table identity must be exact even where the lightweight stage omits weights.
 assert sha(STAGE/'data/china_corrected_90fits/predictions.csv')==sha(CORRECTED_REFERENCE/'predictions.csv')
 orig=load_original('cuda');train=paper_train_once(orig);df=dfs['corrected'];region='ILI% N';orig.TEST_YEAR=2025
 cache,manifest=load_cache(PKG/'data/model_features/cache_cnicR1_N35',[region]);tr,va,te=fold(df,2025);sc,scaler=scaled(cache,region,tr,te[-1]);orig.seed_everything(2026)
 torch.cuda.synchronize();t=time.perf_counter();model,tl,vl,stopped,ti,vi=train(df,region,int(df.index[df.year<2025].max()),sc,[]);torch.cuda.synchronize();elapsed=time.perf_counter()-t
 assert ti==tr and vi==va
 cp=CORRECTED_REFERENCE/'weights/2025_ILIpct_N_IF_Energy_seed2026.pt';arch=torch.load(cp,map_location='cpu',weights_only=True)
 diffs={k:float(torch.max(torch.abs(model.state_dict()[k].cpu()-v))) for k,v in arch['state_dict'].items()}
 assert max(diffs.values())<1e-7,diffs
 predictions=orig.evaluate_on_origins(model,df[region].to_numpy(float),region,te,sc,[])[-1]
 old=pd.read_csv(CORRECTED_REFERENCE/'predictions.csv');old=old[(old.test_year==2025)&(old.region==region)&(old.algorithm=='IF+Energy')&(old.seed==2026)&(old.split=='test')].sort_values('target_idx')
 error=float(np.max(np.abs(predictions-old.y_pred.to_numpy())));assert error<1e-7
 torch.save(dict(state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},data_sha256=EXPECTED['corrected'],reference_checkpoint_sha256=sha(cp),reference_kind='exact training spot reproduction',training_seconds=elapsed),out/'K35_f4_corrected_N_2025_seed2026.pt')
 write_csv(out/'epochs.csv',pd.DataFrame(dict(epoch=np.arange(1,len(tl)+1),train_delta_mse=tl,validation_delta_mse=vl)))
 write_json(out/'report.json',dict(status='PASS',reference_checkpoint=str(cp),reference_checkpoint_sha256=sha(cp),staged_predictions_sha256=sha(STAGE/'data/china_corrected_90fits/predictions.csv'),maximum_weight_tensor_difference=max(diffs.values()),maximum_test_prediction_difference=error,best_epoch=int(np.argmin(vl))+1,reference_best_epoch=arch['best_epoch'],training_seconds=elapsed,source_sha256=sha(SOURCE),protocol_sha256=sha(PKG/'code/retrained/paper_protocol.py'),runner_sha256=sha(__file__)))
 print(json.dumps(dict(event='preflight_PASS',weight_difference=max(diffs.values()),prediction_difference=error,seconds=elapsed)),flush=True)
def references():
 for version,source in [('corrected',CORRECTED_REFERENCE),('snapshot',SNAPSHOT_REFERENCE)]:
  d=HERE/version/'K35_f4';d.mkdir(parents=True,exist_ok=True)
  p=pd.read_csv(source/'predictions.csv');p.insert(0,'version',version);p.insert(1,'config','K35_f4');write_csv(d/'predictions.csv',p[PRED_COLS])
  m=pd.read_csv(source/'metrics.csv');m.insert(0,'version',version);m.insert(1,'config','K35_f4');write_csv(d/'metrics.csv',m);write_csv(d/'summary.csv',summarize(m))
  rows=[]
  for cp in (source/'weights').glob('*.pt'):rows.append(dict(version=version,config='K35_f4',checkpoint=str(cp),sha256=sha(cp),timing_source=str(source/'run_log.jsonl')))
  assert len(rows)==90;write_csv(d/'reference_weights.csv',rows)
  write_json(d/'report.json',dict(status='completed',kind='reused existing reference fits; no new reference training except preflight spot',source=str(source),predictions_sha256=sha(source/'predictions.csv'),report_sha256=sha(source/'report.json'),new_models=0,reused_models=90,config='K35_f4',version=version))
 aggregate()
def ready(version,config):
 d=FEATURES/version/config
 if not ((d/'bundle_report.json').exists() and (d/'manifest.csv').exists()):return False
 return True
def run_bundle(version,config,dfs):
 out=HERE/version/config;out.mkdir(parents=True,exist_ok=True)
 if (out/'report.json').exists():return
 for name in ['weights','logs','runs']:(out/name).mkdir(exist_ok=True)
 folder=FEATURES/version/config;K,cutoff=CONFIGS[config];df=dfs[version];start=time.perf_counter()
 orig=load_original('cuda');orig.POAFD_N_RAW=K;orig.FREQ_SUBANNUAL_MAX=cutoff;train=paper_train_once(orig)
 cache,manifest=load_cache(folder,['ILI% N','ILI% S']);write_csv(out/'consumed_cache_manifest.csv',manifest)
 # Exact fresh sample checks use candidate parameters and the same workbook.
 checks=[]
 for region in ['ILI% N','ILI% S']:
  y=df[region].to_numpy(float)
  for o in [472,677]:
   fresh=orig.compute_if6_full(y[o-51:o+1]);error=float(np.max(np.abs(fresh-cache.get(region,o))));assert np.allclose(fresh,cache.get(region,o),rtol=1e-9,atol=1e-9),(version,config,region,o,error)
   checks.append(dict(region=region,origin_idx=o,max_feature_difference=error))
 write_json(out/'fresh_feature_checks.json',checks)
 configmeta=dict(status='running',version=version,dataset_revision=REVISION[version],config=config,K=K,frequency_upper_cutoff=cutoff,window=52,data_sha256=EXPECTED[version],data_path=str(DATA[version]),seeds=list(range(2026,2031)),source_sha256=sha(SOURCE),protocol_sha256=sha(PKG/'code/retrained/paper_protocol.py'),staged_runner_sha256=sha(STAGE/'data/china_corrected_multiyear_runner.py'),runner_sha256=sha(__file__),feature_bundle_report_sha256=sha(folder/'bundle_report.json'),consumed_cache_manifest_sha256=sha(out/'consumed_cache_manifest.csv'),normalization='same per-fold overlapping training-window channel zscore, ddof=0; ablation after scaling',training='original network, Adam lr 1e-3, cosine T_max120, max120 epochs, patience15, validation-only checkpoint, all 5 seeds reported',gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),started_at=stamp())
 write_json(out/'config.json',configmeta)
 metrics=[];predictions=[];runs=[];scalers=[];folds=[];weights=[]
 for year in [2023,2024,2025]:
  orig.TEST_YEAR=year;tr,va,te=fold(df,year);maxlabel=int(df.index[df.year<year].max())
  folds.append(dict(version=version,config=config,test_year=year,n_train=len(tr),n_validation=len(va),n_test=len(te),last_train_target=tr[-1]+1,first_validation_target=va[0]+1,first_test_target=te[0]+1,no_target_overlap=True))
  for region in ['ILI% N','ILI% S']:
   # Snapshot southern series/caches are byte-identical, so reuse the corrected fits.
   if version=='snapshot' and region=='ILI% S':continue
   sc,scaler=scaled(cache,region,tr,te[-1]);scalers.append(dict(version=version,config=config,test_year=year,region=region,**scaler));write_json(out/'scalers.json',scalers)
   y=df[region].to_numpy(float)
   for algorithm,zero in [('IF+Energy',[]),('Energy-only',[0,1,2])]:
    for seed in range(2026,2031):
     rid=f"{year}_{region.replace('%','pct').replace(' ','_')}_{algorithm.replace('+','_').replace('-','_')}_seed{seed}";recordpath=out/'runs'/(rid+'.json');cp=out/'weights'/(rid+'.pt')
     if recordpath.exists():
      record=json.loads(recordpath.read_text(encoding='utf-8'));assert record['data_sha256']==EXPECTED[version] and record['runner_sha256']==sha(__file__) and record['weight_sha256']==sha(cp)
     else:
      assert not cp.exists(),f'Partial checkpoint requires manual audit: {cp}'
      orig.seed_everything(seed);torch.cuda.synchronize();fitstart=time.perf_counter()
      model,tl,vl,stopped,ti,vi=train(df,region,maxlabel,sc,zero)
      torch.cuda.synchronize();training_seconds=time.perf_counter()-fitstart;assert ti==tr and vi==va
      best=int(np.argmin(vl))+1
      torch.save(dict(state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},version=version,config=config,test_year=year,region=region,algorithm=algorithm,seed=seed,best_epoch=best,stopped_epoch=stopped,train_origins=tr,validation_origins=va,test_origins=te,data_sha256=EXPECTED[version],runner_sha256=sha(__file__),normalization=scaler,training_seconds=training_seconds),cp)
      write_csv(out/'logs'/(rid+'.csv'),pd.DataFrame(dict(epoch=np.arange(1,len(tl)+1),train_delta_mse=tl,validation_delta_mse=vl)))
      rm=[];rp=[]
      for split,origins in [('validation',va),('test',te)]:
       true,pred=orig.evaluate_on_origins(model,y,region,origins,sc,zero)[-2:]
       rm.append(dict(version=version,config=config,test_year=year,region=region,algorithm=algorithm,seed=seed,split=split,best_epoch=best,stopped_epoch=stopped,**metric(true,pred)))
       rp.extend(dict(version=version,config=config,test_year=year,region=region,algorithm=algorithm,seed=seed,split=split,origin_idx=o,target_idx=o+1,year=int(df.iloc[o+1].year),week=int(df.iloc[o+1].week),y_true=float(a),y_pred=float(b)) for o,a,b in zip(origins,true,pred))
      record=dict(version=version,config=config,run_id=rid,seed=seed,algorithm=algorithm,region=region,test_year=year,training_seconds=training_seconds,best_epoch=best,stopped_epoch=stopped,min_validation_delta_mse=float(min(vl)),weight_path=str(cp),weight_sha256=sha(cp),data_sha256=EXPECTED[version],runner_sha256=sha(__file__),completed_at=stamp(),metrics=rm,predictions=rp)
      write_json(recordpath,record)
     metrics.extend(record['metrics']);predictions.extend(record['predictions']);runs.append({k:v for k,v in record.items() if k not in ['metrics','predictions']});weights.append(dict(version=version,config=config,run_id=rid,weight_path=str(cp),weight_sha256=record['weight_sha256'],training_seconds=record['training_seconds'],kind='new fit'))
     write_csv(out/'metrics.csv',metrics);write_csv(out/'predictions.csv',pd.DataFrame(predictions)[PRED_COLS]);write_csv(out/'weight_provenance.csv',weights)
     write_json(out/'progress.json',dict(status='running',version=version,config=config,trained=len(runs),target_new_fits=60 if version=='corrected' else 30,last_run=rid,elapsed_seconds=time.perf_counter()-start))
     with (out/'run_log.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(runs[-1],ensure_ascii=False)+'\n')
     aggregate();print(json.dumps(dict(event='fit',version=version,config=config,completed=len(runs),year=year,region=region,algorithm=algorithm,seed=seed,training_seconds=record['training_seconds']),ensure_ascii=False),flush=True)
 if version=='snapshot':
  corrected=HERE/'corrected'/config
  assert (corrected/'report.json').exists()
  assert np.array_equal(dfs['snapshot']['ILI% S'].to_numpy(),dfs['corrected']['ILI% S'].to_numpy())
  for o in range(51,781):
   p=FEATURES/'corrected'/config/f'ILIpct_S_{o}_seqlen52.npy';assert np.array_equal(cache.get('ILI% S',o),np.load(p,allow_pickle=False))
  p=pd.read_csv(corrected/'predictions.csv');p=p[p.region=='ILI% S'].copy();p['version']='snapshot';predictions.extend(p[PRED_COLS].to_dict('records'))
  m=pd.read_csv(corrected/'metrics.csv');m=m[m.region=='ILI% S'].copy();m['version']='snapshot';metrics.extend(m.to_dict('records'))
  z=json.loads((corrected/'scalers.json').read_text(encoding='utf-8'));scalers.extend(dict(r,version='snapshot',reused_from=str(corrected/'scalers.json')) for r in z if r['region']=='ILI% S')
  w=pd.read_csv(corrected/'weight_provenance.csv');w=w[w.run_id.str.contains('ILIpct_S')].copy();w['version']='snapshot';w['kind']='reused corrected south after all 730 arrays and raw values matched';weights.extend(w.to_dict('records'))
 write_csv(out/'predictions.csv',pd.DataFrame(predictions)[PRED_COLS]);write_csv(out/'metrics.csv',metrics);write_csv(out/'summary.csv',summarize(pd.DataFrame(metrics)));write_csv(out/'fold_assertions.csv',folds);write_json(out/'scalers.json',scalers);write_csv(out/'weight_provenance.csv',weights)
 configmeta.update(status='completed',completed_at=stamp(),new_fits=len(runs),reused_south_fits=30 if version=='snapshot' else 0,total_equivalent_fits=60,prediction_rows=len(predictions),metric_rows=len(metrics),total_training_seconds=float(sum(r['training_seconds'] for r in runs)),elapsed_seconds=time.perf_counter()-start)
 assert len(predictions)==6240 and len(metrics)==120
 write_json(out/'report.json',configmeta);write_json(out/'progress.json',dict(status='completed',new_fits=len(runs),total_equivalent_fits=60))
 aggregate();print(json.dumps(dict(event='bundle_completed',version=version,config=config,new_fits=len(runs)),ensure_ascii=False),flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wait-seconds',type=int,default=3600);args=ap.parse_args();sys.stdout.reconfigure(encoding='utf-8',line_buffering=True)
 assert torch.cuda.is_available();dfs={}
 for version,path in DATA.items():
  assert sha(path)==EXPECTED[version];df=pd.read_excel(path).sort_values(['year','week']).reset_index(drop=True);assert len(df)==782 and np.isfinite(df[['ILI% N','ILI% S']].to_numpy(float)).all();dfs[version]=df
 write_json(HERE/'session.json',dict(status='running',started_at=stamp(),gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),python=sys.version,platform=platform.platform(),source_sha256=sha(SOURCE),protocol_sha256=sha(PKG/'code/retrained/paper_protocol.py'),runner_sha256=sha(__file__),candidate_configs=list(CONFIGS),planned_new_fits=360))
 preflight(dfs);references();pending=[(v,c) for v in ['corrected','snapshot'] for c in CONFIGS];last_progress=time.monotonic()
 while pending:
  picked=None
  for version,config in pending:
   if ready(version,config) and (version=='corrected' or (HERE/'corrected'/config/'report.json').exists()):picked=(version,config);break
  if picked is None:
   if time.monotonic()-last_progress>args.wait_seconds:raise TimeoutError('No verified cache bundle arrived within bounded wait')
   write_json(HERE/'waiting_for_features.json',dict(status='waiting',pending=[dict(version=v,config=c) for v,c in pending],at=stamp()));time.sleep(5);continue
  run_bundle(*picked,dfs);pending.remove(picked);last_progress=time.monotonic()
 write_json(HERE/'completion.json',dict(status='completed',at=stamp(),planned_new_fits=360,completed_bundles=8,reference_reuse_bundles=2));print('ALL CANDIDATE TRAINING COMPLETED',flush=True)
if __name__=='__main__':
 raise SystemExit("Use portable_refit.py for reproduction from the repository.")
