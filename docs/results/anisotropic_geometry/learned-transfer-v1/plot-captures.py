"""Make a compact comparison from the authenticated learned transfer scores."""
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'learned-transfer-v1',
                     'axes.spines.right':False,'axes.spines.top':False})


def main(root,out):
    p=json.loads((root/'summary.json').read_text())
    tags=['scalar','V2','V3-width128','V4-first-order','first','A','C','D']
    short=['Scalar','V2','V3-128','V4-first','Analytic first','Radial A','Integral C','Integral D']
    fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    x=np.arange(len(tags))
    for i,kind in enumerate(('total','specular')):
        y=[100*p['pooled_counts'][a][kind]['wrong']/p['pooled_counts'][a][kind]['resolved'] for a in tags]
        axs[0].bar(x+(i-.5)*.35,y,width=.34,color=('#0072B2','#D55E00')[i],label=kind.title())
    axs[0].set(ylabel='Wrong descent (%)',title='Fitted-light normal-descent fidelity')
    axs[0].legend(frameon=False)
    axs[1].bar(x,[p['held_rmse'][a] for a in tags],color=['#767676']+['#0072B2']*3+['#767676']+['#888888']*3)
    axs[1].set(ylabel='Held linear RGB RMSE',title='Same held observations and energy controls')
    for ax in axs:
        ax.set_xticks(x,short,rotation=30,ha='right')
        ax.grid(axis='y',alpha=.20)
    fig.savefig(out,metadata={'Date':None})
    out.write_text('\n'.join(line.rstrip() for line in out.read_text().splitlines())+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
