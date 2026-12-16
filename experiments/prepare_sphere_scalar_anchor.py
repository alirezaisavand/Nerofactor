"""Build and check the deterministic scalar table without fitting a model."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments import fit_sphere_moments as v1
from infrastructure.signatures import require
from scientific_variants import geometry_spd_appearance_gate28 as quadrature
from scientific_variants import sphere_anchored_moments as anchored
from scientific_variants import sphere_moment_teacher as teacher
from scientific_variants import sphere_moments as base

COSINE_SIZE = 65
WIDTH_SIZE = 65
ORDER = 48
PANEL_ORDER = 64
ANCHOR_ROOT = Path('/home/isavand/paper/evidence/sphere-scalar-anchor-v2-961ce94d13ff46c6aa5e60582e0dfd0')


def pole_limit(values,logs,charge):
    """Resolve the m=1 polar derivative with two shrinking slope probes."""
    one = base.ORDER[0]==1
    probes = []
    for sine in (.001,.002):
        c = torch.full_like(logs,(1-sine**2)**.5)
        packed = torch.cat([table_values(ci,qi,charge) for ci,qi in zip(c.split(8),logs.split(8))])
        spin = sine/(sine**2+anchored.SPIN_SCALE**2)**.5
        probes.append(packed[:,2:].reshape(len(logs),2,36)[:,:,one]/spin)
    values[-1,:,2:].reshape(len(logs),2,36)[:,:,one] = (4*probes[0]-probes[1])/3


def geometry(c,log_q):
    eye = torch.eye(3,dtype=c.dtype)
    n = eye[:,2].expand(len(c),3)
    v = torch.stack(((1-c.square()).clamp_min(0).sqrt(),torch.zeros_like(c),c),1)
    tangent = eye[:,:2].expand(len(c),3,2)
    q = torch.eye(2,dtype=c.dtype)*log_q.exp()[:,None,None]
    return n,v,q,tangent


def table_values(c,log_q,charge):
    n,v,q,u = geometry(c,log_q)
    rule = quadrature.Rule(ORDER,ORDER)
    charge(len(c)*rule.slots)
    nodes = tuple(torch.as_tensor(x,dtype=c.dtype) for x in quadrature.quadrature(rule))
    wi,w,fifth = quadrature.slope_rule(q,u,n,v,nodes,rule.measure)
    weights = torch.stack((w,w*fifth),1)
    mass = weights.sum(2)
    require(bool((mass>0).all() and (mass[:,0]>mass[:,1]).all()),'Invalid scalar masses')
    local = wi @ base.reflection_frame(n,v,u)
    h = quadrature.harmonics(local,teacher.polynomials())
    conditional = (weights @ h)/mass[...,None]
    require(float(conditional[:,:,36:].abs().max())<1e-9,'Scalar reflection mirror check failed')
    return torch.cat((mass[:,:1].log(), (mass[:,1].log()-(mass[:,0]-mass[:,1]).log())[:,None],
                      conditional[:,:,:36].flatten(1)),1)


def make_table(charge):
    alpha = torch.linspace(0,torch.pi,COSINE_SIZE,dtype=torch.float64)
    cosine = 1e-4+(1-1e-4)*(1-alpha.cos())/2
    logs = torch.linspace(anchored.LOG_Q_MIN,0,WIDTH_SIZE,dtype=torch.float64)
    c,q = torch.meshgrid(cosine,logs,indexing='ij')
    data = torch.cat([table_values(ci,qi,charge) for ci,qi in zip(c.flatten().split(8),q.flatten().split(8))])
    values = data.reshape(COSINE_SIZE,WIDTH_SIZE,-1)
    sin = (1-cosine.square()).sqrt()
    spin = sin/(sin.square()+anchored.SPIN_SCALE**2).sqrt()
    m = torch.as_tensor(base.ORDER[0])
    angular = values[:,:,2:].reshape(COSINE_SIZE,WIDTH_SIZE,2,36)
    # Keep the m=0 samples and the first-order polar behavior. Extend the
    # m>1 coefficients from well-conditioned knots instead of dividing noisy
    # quadrature moments by a vanishing high spin power.
    good = int(torch.where(spin>=.5)[0][-1])
    angular[:-1] /= spin[:-1,None,None,None].pow(m)
    zero,high = m==0,m>=2
    pole_limit(values,logs,charge)
    angular[good+1:,:,:,high] = angular[good:good+1,:,:,high].clone()
    require(bool(torch.isfinite(values).all() and torch.isfinite(angular[-1,:,:,zero]).all()),
            'Nonfinite scalar coefficients')
    return dict(cosine=cosine.numpy(),log_q=logs.numpy(),table=values.numpy())


def scalar_panel():
    # Off-knot incidence×width states and explicit pole and grazing cases.
    c = torch.tensor([.0044,.013,.083,.301,.603,.852,.974,.995,.9997,1.],dtype=torch.float64)
    widths = torch.tensor([.041,.073,.155,.339,.501,.743,.987],dtype=c.dtype)
    c,width = (x.flatten() for x in torch.meshgrid(c,widths,indexing='ij'))
    return c,width.log()*2


def evaluate(table,charge):
    torch.manual_seed(6033)
    net = anchored.AnchoredMoments(anchored.ScalarAnchor(**table)).double()
    c,log_q = scalar_panel()
    eye = torch.eye(3,dtype=c.dtype)
    view = geometry(c,log_q)[1]
    frames = eye.expand(len(c),3,3)

    def args(delta):
        # Normal perturbation in radians with fixed world view, plus log q.
        normal = F.normalize(frames[:,:,2]+delta[:,:2]@eye[:2],dim=1)
        q = eye[:2,:2]*(log_q+delta[:,2]).exp()[:,None,None]
        return normal,view,q,base.spd.frame(normal)

    def target(delta):
        return torch.cat([teacher.integrate(*a,PANEL_ORDER,charge,independent=True)
                          for a in zip(*(x.split(4) for x in args(delta)))])
    zeros = torch.zeros((len(c),3),dtype=c.dtype)
    truth = target(zeros)
    p = v1.predict(net,*args(zeros))
    target_cols,pred_cols = [],[]
    for i in range(3):
        delta = torch.zeros_like(zeros)
        delta[:,i] = .0005
        target_cols.append((target(delta)-target(-delta))/.001)
        pred_cols.append(torch.func.jvp(lambda z:v1.predict(net,*args(z)),(zeros,),(delta/.0005,))[1])
    j,k = torch.stack(pred_cols,2),torch.stack(target_cols,2)
    report = v1.errors(p,j,truth,k)
    report['pole'] = v1.errors(p[-7:],j[-7:],truth[-7:],k[-7:])
    report['schlick_ratio_log_odds'] = v1.summary((torch.logit(p[:,145]/p[:,144])-
                                                 torch.logit(truth[:,145]/truth[:,144])).abs())
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,required=True)
    args = cli.parse_args()
    require(args.output==ANCHOR_ROOT,'Unexpected scalar anchor location')
    args.output.mkdir()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    count = 0
    start = monotonic()
    def charge(n):
        nonlocal count
        count += n
        require(count <= (COSINE_SIZE+2)*WIDTH_SIZE*4*ORDER**2+70*7*4*PANEL_ORDER**2,'Scalar direction cap')
    table = make_table(charge)
    np.savez(args.output/'anchor.npz',**table)
    report = evaluate(table,charge)
    v1.write(args.output/'anchor-receipt.json',dict(directions=count,seconds=monotonic()-start,
        anchor_sha256=v1.digest(args.output/'anchor.npz'),comparison=report))
    print(report)


if __name__=='__main__':
    main()
