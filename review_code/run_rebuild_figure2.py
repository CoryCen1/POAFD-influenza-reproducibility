"""Regenerate the 2024 northern Figure 2 components with the archived numerical implementations."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'legacy/decomposition'))
import make_decomposition_comparison_2024 as original
from run_figure2 import plot
df=pd.read_excel(HERE/'assets/historical_rawdata.xlsx');df=df[df.year==2024].sort_values('week');assert df.week.tolist()==list(range(1,53))
y=df['ILI% N'].to_numpy(float);rows=[];report=[]
for name,result in zip(['POAFD','Haar wavelet','EMD','VMD'],[original.poafd_decomposition(y),original.wavelet_decomposition(y),original.emd_decomposition(y),original.vmd_decomposition(y)]):
 rows.append(pd.DataFrame(dict(method=name,week=df.week.to_numpy(),observed=y,trend=result.trend,seasonal=result.seasonal,high_frequency=result.high)))
 report.append(dict(method=name,reconstruction_rmse=result.rmse,max_abs_residual=result.max_abs_residual))
curves=pd.concat(rows,ignore_index=True);reference=pd.read_csv(HERE/'assets/Figure_2_components.csv')
assert curves[['method','week']].equals(reference[['method','week']])
err=float(np.max(np.abs(curves.iloc[:,2:].to_numpy()-reference.iloc[:,2:].to_numpy())))
assert err<1e-9,err
out=HERE/'outputs';out.mkdir(exist_ok=True);curves.to_csv(out/'Figure_2_components_regenerated.csv',index=False)
plot(curves)
(out/'Figure_2_regeneration_check.json').write_text(json.dumps(dict(status='PASS',rows=len(curves),max_difference_from_authored_components=err,algorithms=report),indent=2),encoding='utf-8')
print('PASS: Figure 2 recomputed from 2024 raw values; component maximum difference',err)
