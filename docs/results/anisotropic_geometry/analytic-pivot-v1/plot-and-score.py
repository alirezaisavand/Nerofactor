"""Apply the predeclared Gate 27 geometry criteria and plot saved metrics."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def orientations(decoders, candidate, comparator, scope, light=None):
    result=np.zeros(4,dtype=int)
    for tag,data in decoders['matched'].items():
        if light is not None and not tag.startswith(light+'-'):
            continue
        key=f'{candidate}-{comparator}'
        if key in data:
            row=data[key][scope]
            before,after=row['first_wrong'],row['second_wrong']
        else:
            row=data[f'{comparator}-{candidate}'][scope]
            before,after=row['second_wrong'],row['first_wrong']
        result+=np.array([row['eligible'],row['count'],before,after])
    eligible,count,before,after=map(int,result)
    return dict(eligible=eligible,count=count,comparator_wrong=before,candidate_wrong=after,
                improvement_pp=100*(before-after)/count)


def total_rmse(decoders,arm):
    a=[x[arm]['total'] for x in decoders['scores'].values()]
    return np.sqrt(sum(x['specular_RGB_RMSE']**2*x['true_count'] for x in a)/sum(x['true_count'] for x in a))


def main(root,out):
    out.mkdir(exist_ok=True,parents=True)
    a=json.loads((root/'direct.json').read_text())
    cfg=json.loads((root/'configuration.json').read_text())['plan']['gate27']
    p=root/'decoders.json'
    d=json.loads(p.read_text()) if p.exists() else None
    names=('scalar','first','covariance')
    rr={}
    if d is not None:
        light_names=sorted({tag.split('-')[0] for tag in d['scores']})
        for key in names[1:]:
            pooled={b:{kind:orientations(d,key,b,kind) for kind in ('total','specular')} for b in ('scalar','A','C','D')}
            light={l:{b:{kind:orientations(d,key,b,kind,l) for kind in ('total','specular')} for b in ('scalar','A','C','D')}
                   for l in light_names}
            rmse={k:float(total_rmse(d,key)/total_rmse(d,k)) for k in ('scalar','A','C','D')}
            gates=dict(pooled=all(pooled[b][k]['improvement_pp']>=cfg['pooled_total_and_specular_required_improvement_pp_over_scalar_and_A']
                                  for b in ('scalar','A') for k in ('total','specular')),
                       per_light=all(c['C'][k]['improvement_pp']>=-cfg['maximum_descent_regression_pp_per_light_compared_to_C']
                                     for c in light.values() for k in ('total','specular')),
                       rgb=all(rmse[k]<=cfg['maximum_held_RGB_rmse_ratio_to_scalar_and_A'] for k in ('scalar','A')))
            rr[key]=dict(pooled=pooled,per_light=light,rmse_ratios=rmse,gates=gates,ready=all(gates.values()))
        summary=dict(criteria=rr,rmse={k:float(total_rmse(d,k)) for k in (*names,'A','B','C','D')},
                     per_arm={k:{t:sum(x[k][t]['wrong_descent'] for x in d['scores'].values())
                                 for t in ('total','specular')} for k in (*names,'A','B','C','D')})
        (out/'gate27-summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'sphere-analytic','axes.spines.right':False,'axes.spines.top':False})
    fig,axs=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    x=np.arange(3)
    color=('#767676','#0072B2','#D55E00')
    for i,k in enumerate(names):
        panel=a['held'][k]
        axs[0].bar(x+(i-1)*.24,[panel[m]['p95'] for m in ('normal','tensor','unnormalized_normal')],.23,label=k,color=color[i])
    axs[0].set(xticks=x,xticklabels=['Normal','Tensor','Energy normal'],ylabel='Relative P95 error',
               title='Teacher Jacobian accuracy')
    keys=(*names,'A','C','D') if d else names
    x=np.arange(len(keys))
    for i,scope in enumerate(('total','specular') if d else ('held','stress')):
        z=[sum(p[k][scope]['wrong_descent'] for p in d['scores'].values())/
           sum(p[k][scope]['resolved'] for p in d['scores'].values()) if d else
           a[scope][k]['known_light']['wrong_or_flat']/a[scope][k]['known_light']['defined'] for k in keys]
        axs[1].bar(x+(i-.5)*.35,100*np.array(z),.34,label=scope,color=color[i+1])
    axs[1].set(xticks=x,xticklabels=keys,ylabel='Wrong descents (%)',title='Fitted-light geometry signal' if d else 'Known-light geometry signal')
    axs[1].tick_params(axis='x',rotation=20)
    for ax in axs: ax.legend(frameon=False,fontsize=8)
    path=out/'analytic-comparison.svg'
    fig.savefig(path,metadata={'Date':None})
    path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
