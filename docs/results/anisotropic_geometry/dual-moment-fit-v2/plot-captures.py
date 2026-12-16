"""Compare V1 and V2 development captures without querying either model."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments import fit_sphere_anchored_moments as fit
from scientific_variants.sphere_moments import ORDER

plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'sphere-moments-v2',
                     'axes.spines.right':False,'axes.spines.top':False})
BLUE, ORANGE = '#0072b2', '#d55e00'


def norm(x):
    return np.linalg.norm(x.reshape(len(x),-1),axis=1)


def stats(x):
    return dict(n=len(x),median=float(np.median(x)),p95=float(np.quantile(x,.95)),maximum=float(np.max(x)))


def relative(a,b,floor):
    return norm(a-b)/np.maximum(norm(b),floor)


def unpack(y,j):
    m=y[:,:144].reshape(-1,2,72)
    mass=y[:,144:]
    d=j[:,:144].reshape(-1,2,72,5)
    return m,d,m*mass[:,:,None],d*mass[:,:,None,None]+m[:,:,:,None]*j[:,144:,None,:]


def errors(v,j,t,k):
    m,d,h,e=unpack(v,j)
    a,b,c,f=unpack(t,k)
    ans=dict(features=relative(m,a,.1),normal=relative(d[...,:2],b[...,:2],.25),
             tensor=relative(d[...,2:],b[...,2:],.25),energy=relative(h,c,.05),
             energy_normal=relative(e[...,:2],f[...,:2],.05),
             energy_tensor=relative(e[...,2:],f[...,2:],.05),
             mass=relative(v[:,144:],t[:,144:],.05),
             mass_jac=relative(j[:,144:],k[:,144:],.03))
    bands={}
    for degree in (1,2,4,8,16):
        ids=np.tile(ORDER[1]==degree,2)
        bands[str(degree)]=dict(features=stats(relative(m[:,:,ids],a[:,:,ids],.1)),
            normal=stats(relative(d[:,:,ids,:2],b[:,:,ids,:2],.25)),
            tensor=stats(relative(d[:,:,ids,2:],b[:,:,ids,2:],.25)),
            normal_squared_share=float(((d-b)[:,:,ids,:2]**2).sum()/((d-b)[...,:2]**2).sum()))
    return ans,bands


def save(fig,p):
    fig.savefig(p,metadata={'Date':None})
    p.write_text('\n'.join(x.rstrip() for x in p.read_text().splitlines())+'\n')
    plt.close(fig)


def geometry(items):
    with torch.no_grad():
        n,v,q,_=fit.teacher.physical_state(*items,items[0].new_zeros((len(items[0]),5)))
    v=np.sqrt(np.linalg.eigvalsh(q.numpy()))
    return v


def main(root,out):
    out.mkdir(parents=True,exist_ok=True)
    hist=[json.loads(x) for x in (root/'fit.jsonl').read_text().splitlines()] if (root/'fit.jsonl').exists() else []
    if hist:
        u=[x['update'] for x in hist]
        y=[x['loss'] for x in hist]
        fig,axs=plt.subplots(2,1,figsize=(7,4.6),sharex=True,layout='constrained',height_ratios=[3,1])
        axs[0].plot(u,y,alpha=.45,color=BLUE,label='Logged minibatch')
        if len(u)>=11:
            axs[0].plot(u[10:],[np.median(y[i-10:i+1]) for i in range(10,len(u))],color=BLUE,label='11-record median')
        axs[0].set(ylabel='V2 objective',yscale='log',title='Residual fit and learning-rate schedule')
        axs[0].legend(frameon=False)
        axs[1].plot(u,[x['lr'] for x in hist],color=ORANGE)
        axs[1].set(xlabel='Optimizer update',ylabel='Adam LR')
        save(fig,out/'training.svg')
    if not (root/'development-evidence.npz').exists():
        return
    torch.set_num_threads(2)
    a=fit.numeric(fit.ARCHIVE/'held-evidence.npz')
    b=fit.numeric(root/'development-evidence.npz')
    held,cells=fit.v1.cases(512,1,fit.DEVELOPMENT_SEED)
    assert np.array_equal(cells,a['held_cells'])
    widths=geometry(held)
    angles=np.degrees(np.arccos(a['held_cosine'].clip(-1,1)))
    coord=[angles,np.sqrt(widths.prod(1)),widths[:,1]/widths[:,0]]
    panels={}
    columns=[]
    for panel in ('held','stress','independent_fine'):
        ref=[a[f'{panel}_{x}'] for x in ('teacher','teacher_jac')]
        pairs=[errors(source[f'{panel}_learned'],source[f'{panel}_learned_jac'],*ref) for source in (a,b)]
        panels[panel]={label:dict(metrics={k:stats(x) for k,x in e.items()},bands=g)
                       for label,(e,g) in zip(('V1','V2'),pairs)}
        if panel=='held': columns=[e for e,_ in pairs]
    fig,axs=plt.subplots(1,3,figsize=(11,3.6),sharey=True,layout='constrained')
    cohorts={}
    for x,ax,(label,edges) in zip(coord,axs,(('Incidence from normal (°)',[0,30,60,75,85,91]),
             ('Geometric mean width',[.04,.10,.20,.40,.70,1.01]),('Major/minor ratio',[.99,1.1,1.5,2,4,8,25]))):
        series=[]
        for lo,hi in zip(edges[:-1],edges[1:]):
            m=(x>=lo)&(x<hi)
            if m.any():
                series.append(dict(lo=lo,hi=hi,**{name:{k:stats(z[m]) for k,z in d.items()}
                                        for name,d in zip(('V1','V2'),columns)}))
        cohorts[label]=series
        centers=[(z['lo']+z['hi'])/2 for z in series]
        for name,c in (('V1',ORANGE),('V2',BLUE)):
            for metric,ls in (('normal','-'),('energy_normal','--')):
                ax.plot(centers,[z[name][metric]['p95'] for z in series],marker='o',ms=3,
                        color=c,ls=ls,label=f'{name} '+('conditional' if metric=='normal' else 'energy-weighted'))
        ax.set(xlabel=label,yscale='log')
        ax.grid(alpha=.2)
    axs[0].set_ylabel('Normal Jacobian relative error P95')
    axs[2].legend(fontsize=7,frameon=False)
    save(fig,out/'development-cohorts.svg')
    fig,ax=plt.subplots(figsize=(6.8,3.6),layout='constrained')
    names=list(panels['held']['V1']['bands'])
    for label,color in (('V1',ORANGE),('V2',BLUE)):
        for key,ls in (('normal','-'),('features','--')):
            ax.plot(names,[panels['held'][label]['bands'][n][key]['p95'] for n in names],
                    color=color,ls=ls,marker='o',label=f'{label} {key}')
    ax.set(xlabel='Harmonic degree',ylabel='Relative error P95',title='Held conditional feature and normal errors by degree',yscale='log')
    ax.legend(frameon=False,ncol=2)
    save(fig,out/'harmonic-errors.svg')
    with (out/'held-errors.csv').open('w',newline='') as stream:
        w=csv.writer(stream,lineterminator='\n')
        w.writerow(['state','incidence_deg','geometric_width','width_ratio',*[f'{arm}_{k}' for arm,d in zip(('V1','V2'),columns) for k in d]])
        for i in range(len(angles)):
            w.writerow([i,*(f'{x[i]:.10g}' for x in coord),*(f'{z[i]:.10g}' for d in columns for z in d.values())])
    (out/'comparisons.json').write_text(json.dumps(dict(panels=panels,cohorts=cohorts),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
