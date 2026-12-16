"""Bounded derivative-coverage development with unchanged physical moments."""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
from time import monotonic
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from experiments import fit_sphere_anchored_moments as v2
from experiments.sphere_moment_fixture import perf
from infrastructure.signatures import require

BASE = '01e7fb9c9449906f3e7cc310371acf90a51307a1'
ROOT = v2.ROOT
WORK = dict(v2.LIMITS,seconds=3600,teacher_directions=300000000)
SOURCE = Path(__file__).resolve()
GROUPS = ('polar_high_ratio','narrow','near_isotropic','exact_isotropic')
COUNTS = (768,640,320,320)
ORDER = 48
SUP_SEED = 6035
PHASES = ('teacher','width64','width128')


def sample(counts=COUNTS):
    rng=np.random.default_rng(SUP_SEED)
    intrinsic=[]
    labels=[]
    for i,(label,count) in enumerate(zip(GROUPS,counts)):
        accepted=[]
        while len(accepted)<count:
            c=.004+.996*rng.random()**2
            phi=rng.uniform(0,np.pi/2)
            if i==0:
                c=np.cos(np.deg2rad(rng.uniform(.15,12)))
                lo=rng.uniform(.041,.105)
                hi=rng.uniform(.65,.99)
            elif i==1:
                lo=rng.uniform(.041,.075)
                hi=lo*rng.uniform(1.1,2.25)
            else:
                lo=np.exp(rng.uniform(np.log(.041),np.log(.9)))
                hi=min(lo*rng.uniform(1.,1.10),.99) if i==2 else lo
            coord=np.array([np.sqrt((c-.004)/.996),np.log(lo/.041)/np.log(.98/.041),
                            np.log(hi/lo)/np.log(.99/lo),phi/(np.pi/2)])
            cell=np.clip(np.floor(coord*v2.v1.CELL_SHAPE).astype(int),0,v2.v1.CELL_SHAPE-1)
            if cell.sum()%2==0:
                accepted.append((c,phi,lo,hi,*cell))
        intrinsic.extend(accepted)
        labels.extend([label]*count)
    data=np.array(intrinsic)
    c,phi,lo,hi=data[:,:4].T
    frame=Rotation.random(len(c),random_state=rng).as_matrix()
    theta=np.sqrt(1-c*c)
    view=(frame@np.stack((theta*np.cos(phi),theta*np.sin(phi),c),1)[...,None]).squeeze(-1)
    a,b,w=map(torch.from_numpy,(frame,view,np.stack((lo,hi),1)))
    ambient=v2.teacher.ambient_from_widths(a,w,torch.from_numpy(rng.uniform(-.35,.35,len(c))))
    return (a,b,ambient),data[:,4:].astype(np.int64),np.asarray(labels),data[:,:4]


def tape(anchor,items,axes):
    pieces=[]
    for k in range(0,len(items[0]),256):
        x=tuple(z[k:k+256] for z in items)
        zero=x[0].new_zeros((len(x[0]),5))
        shifts=[zero]
        for axis in axes:
            delta=zero.scatter(1,axis[k:k+256,None],v2.v1.STEP)
            shifts.extend((delta,-delta))
        rows=[]
        for delta in shifts:
            n,v,q,u=v2.teacher.physical_state(*x,delta)
            c,logq,_,_=v2.model.coordinates(n,v,q,u)
            require(bool((c>0).all()),'Training derivative crosses horizon')
            rows.append((n,v,q,u,anchor(c.clamp(0.,1.),logq)))
        pieces.append(tuple(torch.stack(y,1) for y in zip(*rows)))
    return tuple(torch.cat(y) for y in zip(*pieces))


def loss(net,row,target,jac):
    feature,mass,odds=net.physical(*(x.flatten(0,1) for x in row),return_log_ratio=True)
    values=torch.cat((feature,mass),1).reshape(len(target),-1,146)
    y=values[:,0]
    j=((values[:,1::2]-values[:,2::2])/(2*v2.v1.STEP)).transpose(1,2)
    high=np.tile(v2.base.ORDER[1]>=8,4)
    def err(a,b,floor):
        return ((a-b).flatten(1).square().sum(1)/b.flatten(1).square().sum(1).clamp_min(floor**2)).mean()
    angle=err(y[:,:144][:,high],target[:,:144][:,high],.1)
    derivative=err(j[:,:144][:,high],jac[:,:144][:,high],.25)
    ratio=target[:,145].clamp_min(1e-30).log()-(target[:,144]-target[:,145]).clamp_min(1e-30).log()
    return v2.v1.loss_value(y,j,target,jac)+.25*(angle+.5*derivative)+.02*F.smooth_l1_loss(odds.reshape(len(y),-1)[:,0],ratio)


def get_items(d,dtype):
    return tuple(torch.as_tensor(d[k],dtype=dtype) for k in ('frame','view','ambient'))


def axes_report(p,j,t,k):
    return {label:v2.v1.describe(j[:,:144,i],k[:,:144,i],.25)
            for i,label in enumerate(('normal_1','normal_2','trace','deviator_diagonal','deviator_shear'))}


@torch.no_grad()
def training_probe(net,original,supplement):
    results={}
    for label,d in [('original',original),*((g,supplement) for g in GROUPS)]:
        eligible=np.arange(len(d['values'])) if label=='original' else np.flatnonzero(d['groups']==label)
        idx=eligible[np.linspace(0,len(eligible)-1,96,dtype=int)]
        p,j=v2.v1.automatic_jacobian(net,tuple(x[idx] for x in get_items(d,torch.float64)))
        t,k=(torch.from_numpy(d[x][idx]) for x in ('values','jacobian'))
        if label=='original':
            ix=torch.as_tensor(d['axes'][:,idx].T)
            j=j.gather(2,ix[:,None,:].expand(-1,146,-1))
            results[label]=dict(features=v2.v1.describe(p[:,:144],t[:,:144],.1),
                normal=v2.v1.describe(j[:,:144,0],k[:,:144,0],.25),
                tensor=v2.v1.describe(j[:,:144,1],k[:,:144,1],.25))
        else:
            results[label]=v2.report(p,j,t,k)
            results[label]['axes']=axes_report(p,j,t,k)
    return results


def fit(width,out,original,supplement):
    start=monotonic()
    torch.manual_seed(WORK['seed'])
    anchor=v2.model.ScalarAnchor(**v2.numeric(v2.scalar.ANCHOR_ROOT/'anchor.npz')).float()
    net=v2.model.AnchoredMoments(anchor).float()
    if width!=64:
        outputs=net.map[-1].out_features
        net.map=nn.Sequential(nn.Linear(4,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,outputs))
        nn.init.zeros_(net.map[-1].bias)
        nn.init.normal_(net.map[-1].weight,std=.01)
    net.map.requires_grad_(True)
    with torch.no_grad():
        caches=[tape(anchor,get_items(d,torch.float32),torch.from_numpy(d['axes'])) for d in (original,supplement)]
    labels=[tuple(torch.from_numpy(d[k]).float() for k in ('values','jacobian')) for d in (original,supplement)]
    opt=torch.optim.Adam(net.map.parameters(),lr=WORK['initial_lr'])
    rng=torch.Generator().manual_seed(WORK['seed']+2)
    for step in range(1,WORK['updates']+1):
        lr=v2.rate(step,WORK)
        opt.param_groups[0]['lr']=lr
        errors=[]
        for cache,(p,j) in zip(caches,labels):
            idx=torch.randint(len(p),(32,),generator=rng)
            errors.append(loss(net,tuple(x[idx] for x in cache),p[idx],j[idx]))
        obj=.5*(errors[0]+errors[1])
        require(bool(torch.isfinite(obj)),'Nonfinite fitting objective')
        opt.zero_grad(set_to_none=True)
        obj.backward()
        opt.step()
        if step==1 or step%100==0:
            with (out/'fit.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(update=step,loss=float(obj.detach()),original=float(errors[0].detach()),
                    supplement=float(errors[1].detach()),lr=lr,seconds=monotonic()-start))+'\n')
    net.map.requires_grad_(False)
    np.savez(out/'model.npz',**{k:v.detach().numpy() for k,v in net.map.state_dict().items()})
    double=deepcopy(net).double()
    panels=v2.development(double,v2.ARCHIVE/'held-evidence.npz',out)
    probe=training_probe(double,original,supplement)
    with patch.object(np,'math',math,create=True), patch.object(v2.base,'Moments',lambda:deepcopy(net)):
        timing=perf(sizes=(512,),fitted=net)['points'][512]
    gates=v2.gates(panels,timing)
    v2.v1.write(out/'receipt.json',dict(status='completed',width=width,updates=WORK['updates'],
        teacher_directions=0,development=panels,training_probe=probe,gates=gates,
        development_pass=all(gates.values()),final_admission='unmeasured',runtime_512=timing,
        seconds=monotonic()-start,artifacts={p.name:v2.v1.digest(p) for p in sorted(out.iterdir())}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=PHASES)
    parser.add_argument('output',type=Path)
    parser.add_argument('--teacher',type=Path)
    parser.add_argument('--basis',type=Path)
    a=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))==4,'Expected four CPU cores')
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==BASE,'Unexpected V3 base')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    v2.audit_inputs()
    parent=json.loads(v2.FREEZE.read_text())
    require(all(v2.v1.digest(ROOT/k)==v for k,v in parent['source'].items()),'Inherited sources differ')
    require(all(v2.v1.digest(Path(k))==v for k,v in parent['external'].items()),'Runtime fixture files differ')
    require(all(v2.v1.digest(v2.scalar.ANCHOR_ROOT/k)==v for k,v in parent['anchor'].items()),'Anchor differs')
    original=v2.numeric(v2.ARCHIVE/'training-targets.npz')
    dev=v2.numeric(v2.ARCHIVE/'held-evidence.npz')['held_cells']
    require(v2.reserve_identity(original['cells'],dev)==parent['final_reservation'],'Reservation differs')
    cfg=dict(base=BASE,source_sha256=v2.v1.digest(SOURCE),phase=a.phase,output=str(a.output),work=WORK,
             teacher_order=ORDER,teacher_seed=SUP_SEED,groups=dict(zip(GROUPS,COUNTS)),
             mix=[32,32],reserved=parent['final_reservation'])
    if a.phase!='teacher':
        receipt=json.loads((a.teacher/'receipt.json').read_text())
        require(receipt['directions']==sum(COUNTS)*11*4*ORDER**2 and
                receipt['sha256']==v2.v1.digest(a.teacher/'targets.npz'),'Teacher identity differs')
        cfg.update(teacher=str(a.teacher),teacher_sha256=receipt['sha256'])
    if a.phase=='width128':
        require(a.basis is not None and a.basis.is_file(),'Wider fit needs recorded training-error decision')
        cfg['width_decision_sha256']=v2.v1.digest(a.basis)
    a.output.mkdir()
    v2.v1.write(a.output/'configuration.json',cfg)
    start=monotonic()
    try:
        if a.phase=='teacher':
            count=0
            def charge(n):
                nonlocal count
                count+=n
                require(count<=WORK['teacher_directions'],'Teacher cap')
            items,cells,groups,intrinsic=sample()
            forbidden=set(map(tuple,dev))|set(map(tuple,v2.reserved_cells(original['cells'],dev)))
            require(not (set(map(tuple,cells))&forbidden),'Supplement enters evaluation cells')
            axes=torch.arange(5).expand(len(groups),5).T
            with torch.no_grad():
                p,j=v2.v1.query(items,axes,v2.v1.STEP,lambda *x:v2.teacher.integrate(*x,ORDER,charge))
            require(count==sum(COUNTS)*11*4*ORDER**2,'Teacher work differs')
            np.savez(a.output/'targets.npz',frame=items[0],view=items[1],ambient=items[2],
                     cells=cells,axes=axes,groups=groups,intrinsic=intrinsic,values=p,jacobian=j)
            v2.v1.write(a.output/'receipt.json',dict(directions=count,seconds=monotonic()-start,
                        sha256=v2.v1.digest(a.output/'targets.npz')))
        else:
            fit(64 if a.phase=='width64' else 128,a.output,original,v2.numeric(a.teacher/'targets.npz'))
    except BaseException as exc:
        v2.v1.write(a.output/'failure.json',dict(error=repr(exc),seconds=monotonic()-start))
        raise


if __name__=='__main__':
    main()
