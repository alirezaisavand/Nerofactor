"""Report V4 development captures and the static effect of Gram conditioning."""
import json
import runpy
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments import fit_sphere_moments_v4 as v4
from scientific_variants import sphere_anchored_moments as original

v3=v4.v3
plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'sphere-v4',
                     'axes.spines.top':False,'axes.spines.right':False})


def compare_basis(held,stress):
    """Conditioning of usable columns, not a statistical claim about model error."""
    items=tuple(torch.cat(x) for x in zip(held,stress))
    with torch.no_grad():
        n,v,q,u=v3.v2.teacher.physical_state(*items,items[0].new_zeros((len(items[0]),5)))
        _,_,z,d=original.coordinates(n,v,q,u)
        net=original.AnchoredMoments(original.ScalarAnchor(**v3.v2.numeric(v3.v2.scalar.ANCHOR_ROOT/'anchor.npz'))).double()
        zs=original.scalar_spin(z)
        d2=d.abs().square()
        ds=d*torch.rsqrt(d2+original.DEVIATOR_SCALE**2)
        alignment=(d*zs.conj().square()).real
        power=original.base.powers(zs,16)[:,net.residual_p]
        phase=torch.where(net.residual_anti.bool(),power.conj(),power)
        factors=torch.cat((torch.where(net.direct,alignment[:,None],1.),d2[:,None].expand(-1,36)),1)
        basis=(phase*original.base.powers(ds,8)[:,net.residual_q]*factors).numpy()
        radii=np.linalg.eigvalsh(q.numpy())
        polar=((n*v).sum(1).numpy()>np.cos(np.deg2rad(15)))&(radii[:,1]/radii[:,0]>64)
    ratios=[]
    revised=[]
    gains=[]
    for k in range(36):
        if original.base.ORDER[0,k]==0:
            continue
        g=basis[:,net.residual_slot.numpy()==k]
        sv=np.linalg.svd(np.stack((g.real,g.imag),1),compute_uv=False)
        sigma2=sv**2
        eps=v4.model.RIDGE**2
        scale=np.sqrt(eps+sigma2.mean(1,keepdims=True))
        gain=scale/np.sqrt(sigma2+eps)
        valid=sv[:,0]>1e-8
        r=np.divide(sv[:,1],sv[:,0],out=np.zeros(len(sv)),where=valid)
        ratios.append(np.where(valid,r,np.nan))
        revised.append(np.where(valid,r*gain[:,1]/gain[:,0],np.nan))
        gains.append(gain)
    a,b=np.stack(ratios,1),np.stack(revised,1)
    out={}
    for label,sel in [('all',np.ones(len(a),bool)),('polar_high_ratio',polar)]:
        good=np.isfinite(a[sel])
        raw,conditioned=a[sel][good],b[sel][good]
        out[label]=dict(states=int(sel.sum()),slots=len(raw),
            median_raw=float(np.median(raw)),median_conditioned=float(np.median(conditioned)),
            low_ratio_raw=float(np.mean(raw<.001)),low_ratio_conditioned=float(np.mean(conditioned<.001)),
            maximum_regularized_gain=float(np.max(np.stack(gains,1)[sel])))
    return out


def write_plot(fig,out):
    fig.savefig(out,metadata={'Date':None})
    out.write_text('\n'.join(line.rstrip() for line in out.read_text().splitlines())+'\n')
    plt.close(fig)


def main(root,out):
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=True)
    previous=runpy.run_path(str(v4.ROOT/'docs/results/anisotropic_geometry/dual-moment-fit-v3/plot-and-diagnose.py'))
    scores=previous['metrics']
    p3=json.loads(v4.ARCHIVE_MANIFEST.read_text())
    v1=v3.v2.numeric(v3.v2.ARCHIVE/'held-evidence.npz')
    v2=v3.v2.numeric(Path('/home/isavand/paper/evidence/sphere-dual-moment-fit-v2-77342e82e2714cd3811e96fdbc61c5bb/development-evidence.npz'))
    d3=v3.v2.numeric(Path(p3['output'])/'width128'/'development-evidence.npz')
    inventory={'V1':v1,'V2':v2,'V3 width 128':d3}
    paths={}
    for label,key in [('V4 Gram','gram'),('V4 first order','first-order')]:
        ar=root/key/'development-evidence.npz'
        if ar.exists():
            inventory[label]=v3.v2.numeric(ar)
            paths[label]=root/key/'fit.jsonl'
    held,cells=v3.v2.v1.cases(512,1,v3.v2.DEVELOPMENT_SEED)
    assert np.array_equal(cells,v1['held_cells'])
    stress=v3.v2.v1.stress_cases()
    c=v1['held_cosine']
    with torch.no_grad():
        _,_,q,_=v3.v2.teacher.physical_state(*held,held[0].new_zeros((512,5)))
    eigen=np.linalg.eigvalsh(q.numpy())
    report={'conditioning':compare_basis(held,stress),'cohorts':{}}
    for panel in ('held','stress','independent_fine'):
        t,k=(v1[panel+'_'+x] for x in ('teacher','teacher_jac'))
        report[panel]={}
        for label,d in inventory.items():
            data,rel=scores(d[panel+'_learned'],d[panel+'_learned_jac'],t,k)
            report[panel][label]=data
            if panel=='held':
                groups={'polar_<30deg':c>np.cos(np.pi/6),'grazing_85plus':c<=np.cos(np.deg2rad(85)),
                        'width_<.1':np.prod(eigen,1)**.25<.1,
                        'width_ratio_8plus':eigen[:,1]/eigen[:,0]>=64,
                        'near_isotropy':eigen[:,1]/eigen[:,0]<1.1**2}
                report['cohorts'][label]={g:{k:previous['stat'](v[mask]) for k,v in rel.items()}
                                           for g,mask in groups.items()}
    (out/'comparisons.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    paths={'V3 width 128':Path(p3['output'])/'width128'/'fit.jsonl',**paths}
    for label,path in paths.items():
        records=[json.loads(x) for x in path.read_text().splitlines()]
        x=np.array([d['update'] for d in records])
        y=np.array([d['loss'] for d in records])
        axs[0].plot(x[10:],[np.median(y[i-10:i+1]) for i in range(10,len(y))],label=label)
    for label,d in report['held'].items():
        axs[1].plot([1,2,4,8,16],[d['bands'][b]['normal']['p95'] for b in (1,2,4,8,16)],'-o',label=label)
    axs[0].set(xlabel='Optimizer update',ylabel='Mixed objective, rolling median',yscale='log',title='Optimization')
    axs[1].set(xlabel='Harmonic degree',ylabel='Normal Jacobian relative P95',xscale='log',yscale='log',
               xticks=[1,2,4,8,16],xticklabels=[1,2,4,8,16],title='High-band normal derivatives')
    for ax in axs:
        ax.grid(alpha=.2)
        ax.legend(frameon=False,fontsize=8)
    write_plot(fig,out/'fit-and-bands.svg')
    fig,axs=plt.subplots(1,2,figsize=(11,3.8),layout='constrained',sharey=True)
    for label,value in report['cohorts'].items():
        for ax,key in zip(axs,('normal','tensor')):
            ax.plot(['Polar','Grazing','Narrow','High ratio','Near-isotropic'],
                    [v[key]['p95'] for v in value.values()],'-o',label=label)
            ax.set(title=key.title()+' Jacobian',yscale='log')
            ax.tick_params(axis='x',rotation=20)
            ax.grid(alpha=.2)
    axs[0].set_ylabel('Relative error P95')
    axs[1].legend(frameon=False,fontsize=8)
    write_plot(fig,out/'development-cohorts.svg')


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
