"""Recompute signed lag/channel IG for the corrected 2025 manuscript checkpoints on CPU."""
from pathlib import Path
import sys,argparse,json,hashlib
import numpy as np,pandas as pd,torch
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE/'runtime/code/retrained'))
from original_runtime import load_original
CHANNELS=['IF_trend','IF_seasonal_subannual','IF_high_frequency','Energy_trend','Energy_seasonal_subannual','Energy_high_frequency']
def origin_cases(eligible,y):
 change=np.diff(y,prepend=y[0]);maxima=[i for i in eligible[1:-1] if y[i-1]<y[i]>y[i+1]];p=max(maxima,key=lambda i:y[i]);return {'rising':max((i for i in eligible if p-6<=i<p),key=lambda i:change[i]),'peak':p,'declining':min((i for i in eligible if p<i<=p+6),key=lambda i:change[i])}
def integrated_gradients(model,x):
 with torch.no_grad():pred=model(x[None]).item();base=model(torch.zeros_like(x[None])).item()
 for steps in [128,256,512]:
  grid=torch.linspace(0,1,steps+1);path=(x[None]*grid[:,None,None]).requires_grad_(True)
  grad=torch.autograd.grad(model(path).sum(),path)[0];scores=x*((grad[:-1]+grad[1:])/2).mean(0);residual=pred-base-scores.sum().item()
  if abs(residual)<=.003:break
 assert torch.isfinite(scores).all() and abs(residual)<=.003
 return scores.detach().numpy(),pred,base,residual,steps
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true',help='One northern rising case and seed; default reproduces all 30 cases.');args=ap.parse_args()
 torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
 original=load_original('cpu');data=HERE/'assets/corrected_rawdata.xlsx';sha=hashlib.sha256(data.read_bytes()).hexdigest();df=pd.read_excel(data).sort_values(['year','week']).reset_index(drop=True)
 scalers=json.loads((HERE/'assets/scalers.json').read_text(encoding='utf-8'));predictions=pd.read_csv(HERE/'assets/primary_predictions.csv');cases=[];details=[]
 for region in ['ILI% N','ILI% S']:
  if args.smoke and region=='ILI% S':continue
  y=df[region].to_numpy(float);eligible=[int(i)-1 for i in df.index[df.year==2025]];sc=next(s for s in scalers if s['region']==region and s['test_year']==2025)
  for seed in ([2026] if args.smoke else range(2026,2031)):
   cp=HERE/'assets/weights'/f"2025_{region.replace('%','pct').replace(' ','_')}_IF_Energy_seed{seed}.pt";weights=torch.load(cp,map_location='cpu',weights_only=True)
   assert weights['data_sha256']==sha and weights['train_origins']==sc['fit_origins']
   net=original.TransformerIF6();net.load_state_dict(weights['state_dict']);net.eval()
   for phase,o in origin_cases(eligible,y).items():
    if args.smoke and phase!='rising':continue
    features=original.compute_if6_full(y[o-51:o+1]);x=torch.tensor((features-np.array(sc['poafd_mean']))/np.array(sc['poafd_scale']),dtype=torch.float32)
    ig,delta,base,residual,steps=integrated_gradients(net,x)
    target=predictions[(predictions.test_year==2025)&(predictions.region==region)&(predictions.algorithm=='IF+Energy')&(predictions.seed==seed)&(predictions.origin_idx==o)&(predictions.split=='test')];assert len(target)==1
    error=y[o]+delta-float(target.iloc[0].y_pred);assert abs(error)<3e-5
    cases.append(dict(region=region[-1],stage=phase,seed=seed,origin_week=int(df.iloc[o].week),origin_idx=o,predicted_delta_pp=delta,reference_delta_pp=base,completeness_residual_pp=residual,integration_steps=steps,archived_prediction_residual_pp=error))
    details.extend(dict(region=region[-1],stage=phase,seed=seed,lag_weeks=51-i,channel=ch,integrated_gradient_pp=float(ig[i,j])) for i in range(52) for j,ch in enumerate(CHANNELS))
 out=HERE/'outputs'/('ig_smoke' if args.smoke else 'ig');out.mkdir(parents=True,exist_ok=True)
 pd.DataFrame(cases).to_csv(out/'IG_cases.csv',index=False);pd.DataFrame(details).to_csv(out/'IG_by_week_and_channel.csv',index=False)
 reference=pd.read_csv(HERE/'assets/reference_IG_by_week_and_channel.csv');joined=pd.DataFrame(details).merge(reference,on=['region','stage','seed','lag_weeks','channel'],suffixes=('_new','_reference'),validate='one_to_one')
 difference=float(np.max(np.abs(joined.integrated_gradient_pp_new-joined.integrated_gradient_pp_reference)));assert difference<3e-5
 report=dict(status='PASS',cases=len(cases),lag_channel_rows=len(details),max_ig_difference_from_manuscript=difference,max_completeness_residual=max(abs(c['completeness_residual_pp']) for c in cases),max_saved_prediction_error=max(abs(c['archived_prediction_residual_pp']) for c in cases));(out/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report))
if __name__=='__main__':main()
