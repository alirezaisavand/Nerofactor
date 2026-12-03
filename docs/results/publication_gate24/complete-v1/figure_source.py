"""File-only Gate 24 endpoint and native directional-head figures."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from benchmarks import bell_geometry_gate24 as gate
from experiments.evaluate_bell_tensor_appearance_gate24 import deviations, numeric

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('run',type=Path)
parser.add_argument('archive',type=Path)
parser.add_argument('output',type=Path)
args=parser.parse_args()
comparison=gate.read(args.run/'analysis/comparison.json')
held=list(comparison['true_material_L1']['views'])
palette={'Gate22':'#2B6F8A','Gate24':'#A94930'}
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
store={method:{'normal_degrees':[],'displacement':[]} for method in palette}
for camera in held:
    filename=f'evaluate/300000/rasters/{camera}.npz'
    data={'Gate22':numeric(args.archive/filename),'Gate24':numeric(args.run/filename)}
    support=data['Gate22']['common']&data['Gate24']['common']
    for method,arrays in data.items():
        metrics=deviations(arrays,support)
        for name in store[method]: store[method][name].append(metrics[name])
fig,axes=plt.subplots(1,3,figsize=(10.8,3.4),constrained_layout=True)
for method,values in store.items():
    label=method.replace('Gate','Gate ')
    for ax,(name,xlabel,limit) in zip(axes[:2],[('normal_degrees','Signed-normal error (degrees)',30),('displacement','Surface displacement (world units)',.02)]):
        sorted_values=np.sort(np.concatenate(values[name]))
        survival=(len(sorted_values)-np.arange(len(sorted_values)))/len(sorted_values)
        ax.step(sorted_values,survival,where='post',color=palette[method],label=label)
        ax.axvline(limit,lw=.7,c='.6',ls=':')
        ax.set(xlabel=xlabel,yscale='log',ylabel='Fraction at or above error',ylim=(min(survival)*.8,1.1))
    record=comparison['true_material_L1']['scores'][method]['paired']
    xs=np.arange(3)+(-.17 if method=='Gate22' else .17)
    axes[2].bar(xs,[1000*record[x]['RMSE'] for x in ('diffuse','specular','RGB')],.31,label=label,color=palette[method])
axes[0].legend(frameon=False)
axes[2].set(xticks=np.arange(3),xticklabels=['Diffuse','Specular','RGB'],ylabel='Linear RMSE (×10⁻³)')
fig.savefig(args.output/'matched-endpoint.pdf');plt.close(fig)

training=gate.read(args.run/'train/training.json')
rows=training['training_witnesses']
fig,axes=plt.subplots(1,2,figsize=(8,3),constrained_layout=True)
for name,label,color in [('moment_weight','Weight','#2B6F8A'),('moment_bias','Bias','#A94930')]:
    steps=[x['completed'] for x in rows]
    for ax,key in zip(axes,('value','gradient')):
        val=np.array([x['appearance_head'][name][key] for x in rows])
        good=np.isfinite(val)&(val>0)
        ax.plot(np.asarray(steps)[good],val[good],'-o',ms=3,label=label,c=color)
        ax.set(xscale='log',yscale='log',xlabel='Optimizer updates')
axes[0].set_ylabel('Parameter L2 norm')
axes[1].set_ylabel('Gradient L2 norm')
axes[0].legend(frameon=False)
fig.savefig(args.output/'directional-head.pdf');plt.close(fig)
