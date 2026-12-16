"""File-only V3 comparison and covariant basis conditioning diagnostics."""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments import fit_sphere_moments_v3 as v3

plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'sphere-v3','axes.spines.top':False,'axes.spines.right':False})


def norm(x):
    return np.linalg.norm(x.reshape(len(x),-1),axis=1)


def stat(x):
    return dict(n=len(x),median=float(np.median(x)),p95=float(np.quantile(x,.95)),maximum=float(x.max()))


def relative(a,b,floor):
    return norm(a-b)/np.maximum(norm(b),floor)


def metrics(x,j,t,k):
    m=x[:,:144].reshape(-1,2,72)
    a=t[:,:144].reshape(-1,2,72)
    e=v3.v2.energy_jac(torch.from_numpy(x),torch.from_numpy(j)).numpy()
    d=v3.v2.energy_jac(torch.from_numpy(t),torch.from_numpy(k)).numpy()
    p=j[:,:144].reshape(-1,2,72,5)
    q=k[:,:144].reshape(-1,2,72,5)
    axes=('normal_1','normal_2','trace','deviator_diagonal','deviator_shear')
    def one(label,l,r):
        return {key:stat(relative(l[...,i],r[...,i],.25 if label=='conditional' else .05))
                for i,key in enumerate(axes)}
    band={}
    for ell in (1,2,4,8,16):
        sel=np.tile(v3.v2.base.ORDER[1]==ell,2)
        band[ell]=dict(normal=stat(relative(p[:,:,sel,:2],q[:,:,sel,:2],.25)),
                       tensor=stat(relative(p[:,:,sel,2:],q[:,:,sel,2:],.25)),
                       normal_error_share=float(np.sum((p[:,:,sel,:2]-q[:,:,sel,:2])**2)/np.sum((p[...,:2]-q[...,:2])**2)))
    energies=dict(features=relative(m*x[:,144:,None],a*t[:,144:,None],.05),
                  normal=relative(e[...,:2],d[...,:2],.05),tensor=relative(e[...,2:],d[...,2:],.05))
    rel=dict(features=relative(m,a,.1),normal=relative(p[...,:2],q[...,:2],.25),
             tensor=relative(p[...,2:],q[...,2:],.25),mass=relative(x[:,144:],t[:,144:],.05),
             mass_jac=relative(j[:,144:],k[:,144:],.03))
    return dict(energy={k:stat(v) for k,v in energies.items()},conditional={k:stat(v) for k,v in rel.items()},
                axes=one('conditional',p,q),energy_axes=one('energy',e,d),bands=band),rel


@torch.no_grad()
def basis_check(items,truth):
    mod=v3.v2.model
    n,v,q,u=v3.v2.teacher.physical_state(*items,items[0].new_zeros((len(items[0]),5)))
    net=mod.AnchoredMoments(mod.ScalarAnchor(**v3.v2.numeric(v3.v2.scalar.ANCHOR_ROOT/'anchor.npz'))).double()
    c,l,z,d=mod.coordinates(n,v,q,u)
    zs=mod.scalar_spin(z)
    d2=d.abs().square()
    ds=d*torch.rsqrt(d2+mod.DEVIATOR_SCALE**2)
    align=(d*zs.conj().square()).real
    scalar=net.anchor(c.clamp(0.,1.),l)[:,2:].reshape(-1,2,36)
    zp=v3.v2.base.powers(zs,16)
    local=scalar*zp[:,None,net.order]
    ref=net.rotate(torch.from_numpy(truth[:,:144].reshape(-1,2,72)),
                   v3.v2.base.reflection_frame(n,v,u).transpose(1,2))
    target=(torch.complex(ref[:,:,:36],ref[:,:,36:])-local).numpy()
    phase=zp[:,net.residual_p]
    phase=torch.where(net.residual_anti.bool(),phase.conj(),phase)
    modulate=torch.cat((torch.where(net.direct,align[:,None],1.),d2[:,None].expand(-1,36)),1)
    basis=(phase*v3.v2.base.powers(ds,8)[:,net.residual_q]*modulate).numpy()
    rem=np.zeros_like(target)
    coeff=np.zeros(len(c))
    rank_ratio=[]
    for i in range(36):
        g=basis[:,net.residual_slot.numpy()==i]
        matrix=np.stack((g.real,g.imag),1)
        y=np.stack((target[:,:,i].real,target[:,:,i].imag),1)
        left,sv,right=np.linalg.svd(matrix,full_matrices=False)
        inverse=np.divide(1.,sv,out=np.zeros_like(sv),where=sv>np.maximum(1e-8,sv[:,:1]*1e-10))
        co=(right.transpose(0,2,1)*inverse[:,None])@left.transpose(0,2,1)@y
        err=y-matrix@co
        coeff=np.maximum(coeff,np.abs(co).max((1,2)))
        rem[:,:,i]=err[:,0]+1j*err[:,1]
        if v3.v2.base.ORDER[0,i]>0:
            rank_ratio.append(sv[:,1]/np.maximum(sv[:,0],1e-30))
    known=norm(ref.numpy())
    near_pole=(c.numpy()>np.cos(np.deg2rad(15)))&(np.linalg.eigvalsh(q.numpy())[:,1]/np.linalg.eigvalsh(q.numpy())[:,0]>64)
    report={}
    for label,mask in [('all',np.ones(len(c),bool)),('high_ratio_near_pole',near_pole)]:
        if mask.any():
            rr=np.stack(rank_ratio,1)[mask]
            report[label]=dict(pointwise_projection_residual=stat(norm(rem[mask])/np.maximum(known[mask],.1)),
                maximum_minimum_norm_coefficient=stat(coeff[mask]),fraction_order_slots_ratio_below_1e_3=float(np.mean(rr<.001)))
    return report


@torch.no_grad()
def isotropic_differential(root):
    """Project saved exact-isotropic trace-free J into the first-order coefficient span."""
    mod=v3.v2.model
    data=v3.v2.numeric(root/'teacher'/'targets.npz')
    mask=data['groups']=='exact_isotropic'
    items=tuple(x[mask] for x in v3.get_items(data,torch.float64))
    n,v,q,u=v3.v2.teacher.physical_state(*items,items[0].new_zeros((len(items[0]),5)))
    net=mod.AnchoredMoments(mod.ScalarAnchor(**v3.v2.numeric(v3.v2.scalar.ANCHOR_ROOT/'anchor.npz'))).double()
    _,_,z,_=mod.coordinates(n,v,q,u)
    zs=mod.scalar_spin(z)
    zp=v3.v2.base.powers(zs,16)[:,net.residual_p]
    zp=torch.where(net.residual_anti.bool(),zp.conj(),zp)
    spin=(zs.conj()**2)[:,None]
    frame=v3.v2.base.reflection_frame(n,v,u).transpose(1,2)
    deriv=torch.from_numpy(data['jacobian'][mask,:144,3:5])
    local=[net.rotate(deriv[:,:,i].reshape(-1,2,72),frame) for i in range(2)]
    actual=torch.stack([torch.complex(x[:,:,:36],x[:,:,36:]) for x in local],-1).numpy()
    basis=[]
    for d in (1/math.sqrt(2),1j/math.sqrt(2)):
        direct=torch.cat(((d*spin).real.expand(-1,len(net.direct))*net.direct,
                          torch.zeros((len(z),36),dtype=z.real.dtype)),1)
        first=zp*(direct+(net.residual_q==1)*d/mod.DEVIATOR_SCALE)
        basis.append(first.numpy())
    basis=np.stack(basis,1)
    residual=np.zeros_like(actual)
    coeff=np.zeros(len(z))
    ratios=[]
    for i in range(36):
        forms=basis[:,:,net.residual_slot.numpy()==i]
        mat=np.concatenate((forms.real,forms.imag),axis=1)
        y=np.concatenate((actual[:,:,i].transpose(0,2,1).real,actual[:,:,i].transpose(0,2,1).imag),axis=1)
        co=np.linalg.pinv(mat,rcond=1e-10)@y
        err=y-mat@co
        residual[:,:,i]=(err[:,:2]+1j*err[:,2:]).transpose(0,2,1)
        coeff=np.maximum(coeff,np.abs(co).max((1,2)))
        sv=np.linalg.svd(mat,compute_uv=False)
        nonzero=sv[:,0]>0
        ratios.append(sv[nonzero,1]/sv[nonzero,0])
    return dict(relative_projection_residual=stat(norm(residual)/np.maximum(norm(actual),.25)),
                maximum_minimum_norm_coefficient=stat(coeff),
                note='Rank-one columns can be physically redundant. Ratios include redundant modes.',
                fraction_order_slots_ratio_below_1e_3=float(np.mean(np.concatenate(ratios)<1e-3)))


def savefig(fig,p):
    fig.savefig(p,metadata={'Date':None})
    p.write_text('\n'.join(s.rstrip() for s in p.read_text().splitlines())+'\n')
    plt.close(fig)


def main(root,out):
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=True)
    v1=v3.v2.numeric(v3.v2.ARCHIVE/'held-evidence.npz')
    v2=v3.v2.numeric(Path('/home/isavand/paper/evidence/sphere-dual-moment-fit-v2-77342e82e2714cd3811e96fdbc61c5bb/development-evidence.npz'))
    models={'V1':v1,'V2':v2}
    for tag in ('width64','width128'):
        p=root/tag/'development-evidence.npz'
        if p.exists():
            models[tag]=v3.v2.numeric(p)
    held,cells=v3.v2.v1.cases(512,1,v3.v2.DEVELOPMENT_SEED)
    assert np.array_equal(cells,v1['held_cells'])
    stress=v3.v2.v1.stress_cases()
    joined=tuple(torch.cat((a,b)) for a,b in zip(held,stress))
    val={}
    for panel in ('held','stress','independent_fine'):
        teacher=[v1[f'{panel}_{key}'] for key in ('teacher','teacher_jac')]
        val[panel]={k:metrics(d[f'{panel}_learned'],d[f'{panel}_learned_jac'],*teacher)[0] for k,d in models.items()}
    val['cohorts']={}
    for panel,items in [('held',held),('stress',stress)]:
        with torch.no_grad():
            n,v,q,_=v3.v2.teacher.physical_state(*items,items[0].new_zeros((len(items[0]),5)))
            widths=np.sqrt(np.linalg.eigvalsh(q.numpy()))
        angle=np.degrees(np.arccos(np.clip((n*v).numpy().sum(1),-1,1)))
        width=np.sqrt(widths.prod(1))
        ratio=widths[:,1]/widths[:,0]
        masks={'polar_30deg':angle<30,'grazing_85deg':angle>=85,'width_below_point1':width<.1,
               'ratio_above_8':ratio>=8,'ratio_below_1p1':ratio<1.1}
        if panel=='stress':
            masks.update({f'row_{i}':np.arange(len(angle))==i for i in (0,1,2,3,5,6,8,9,11,14,15)})
        t,k=(v1[f'{panel}_{key}'] for key in ('teacher','teacher_jac'))
        val['cohorts'][panel]={name:{label:{metric:stat(values[mask]) for metric,values in
                   metrics(d[f'{panel}_learned'],d[f'{panel}_learned_jac'],t,k)[1].items()}
                   for label,d in models.items()} for name,mask in masks.items() if mask.any()}
    val['basis_probe']=basis_check(joined,np.concatenate((v1['held_teacher'],v1['stress_teacher'])))
    val['isotropic_differential_probe']=isotropic_differential(root)
    (out/'comparisons.json').write_text(json.dumps(val,indent=2,allow_nan=False)+'\n')
    fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for tag in ('width64','width128'):
        p=root/tag/'fit.jsonl'
        if p.exists():
            a=[json.loads(x) for x in p.read_text().splitlines()]
            y=np.array([r['loss'] for r in a])
            x=np.array([r['update'] for r in a])
            axs[0].plot(x,y,lw=.75,alpha=.28)
            axs[0].plot(x[10:],[np.median(y[i-10:i+1]) for i in range(10,len(y))],label=tag)
    axs[0].set(yscale='log',xlabel='Update',ylabel='Mixed objective',title='V3 fitting')
    axs[0].legend(frameon=False)
    for label,value in val['held'].items():
        axs[1].plot([1,2,4,8,16],[value['bands'][k]['normal']['p95'] for k in (1,2,4,8,16)],'-o',label=label)
    axs[1].set(xscale='log',yscale='log',xticks=[1,2,4,8,16],xticklabels=[1,2,4,8,16],
               xlabel='Harmonic degree',ylabel='Normal Jacobian relative error P95',title='Development high-band error')
    axs[1].legend(frameon=False)
    for ax in axs:ax.grid(alpha=.2)
    savefig(fig,out/'fit-and-bands.svg')
    fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained',sharey=True)
    names=list(val['cohorts']['held'])
    labels=['Polar <30°','Grazing ≥85°','Width <.10','Ratio ≥8','Ratio <1.10']
    for ax,metric in zip(axs,('normal','tensor')):
        for label in models:
            ax.plot(labels,[val['cohorts']['held'][k][label][metric]['p95'] for k in names],'-o',label=label)
        ax.set(title=metric.title()+' Jacobian',yscale='log')
        ax.tick_params(axis='x',rotation=29)
        ax.grid(alpha=.2)
    axs[0].set_ylabel('Relative error P95')
    axs[1].legend(frameon=False)
    savefig(fig,out/'development-cohorts.svg')


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
