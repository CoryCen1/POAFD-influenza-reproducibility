"""Redraw the workflow, decomposition and matched 2025 forecast curves locally."""
from pathlib import Path
import subprocess,sys
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;OUT=HERE/'outputs';OUT.mkdir(exist_ok=True)
for name in ['run_figure1.py','run_figure2.py']:subprocess.run([sys.executable,str(HERE/name)],check=True)
d=pd.read_csv(HERE/'assets/china_figure4_source_data.csv');assert len(d)==104
fig,axes=plt.subplots(2,1,figsize=(7.1,5.55),sharex=True,sharey=True)
for ax,region in zip(axes,['ILI% N','ILI% S']):
 g=d[d.region==region].sort_values('week');assert len(g)==52
 rmse=np.sqrt(np.mean((g.predicted_if_energy-g.observed)**2))
 for col,label,color,style in [('observed','Observed','#202124','-'),('predicted_if_energy','POAFD IF+Energy','#0072B2','--'),('persistence','Persistence','#A33E00',':')]:ax.plot(g.week,g[col],style,label=label,color=color,lw=1.5)
 ax.set(title=f'{region} | Seed {int(g.seed.iloc[0])} | Test RMSE {rmse:.3f} pp',ylabel='ILI visits (%)',ylim=(0,12),xlim=(1,52));ax.grid(axis='y',alpha=.25);ax.spines[['top','right']].set_visible(False)
axes[0].legend(frameon=False,ncol=3);axes[1].set_xlabel('Target surveillance week in 2025');fig.tight_layout()
fig.savefig(OUT/'Figure_4_reproduced.pdf');fig.savefig(OUT/'Figure_4_reproduced.png',dpi=220);plt.close(fig)
print('Redrew Fig1/Fig2/forecasts from packaged assets:',OUT)
