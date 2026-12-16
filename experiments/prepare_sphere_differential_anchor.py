"""Numerical first-order isotropic density scores under the V3 physical kernel."""
import argparse
import json
from pathlib import Path
from time import monotonic
import os
from unittest.mock import patch

import numpy as np
import torch

from experiments import fit_sphere_moments_v4 as v4
from experiments.sphere_moment_fixture import perf,symmetry
from infrastructure.signatures import require
from scientific_variants import geometry_spd_appearance_gate28 as integration
from scientific_variants import sphere_differential_moments as differential

fit=v4.v3
v2=fit.v2
ORDER=48
SIZE=65
MAX_DIRECTIONS=(SIZE+2)*SIZE*4*ORDER**2


def physical_response(c,log_q,charge):
    """Differentiate the normalized moments by the fixed-slope density score."""
    n,v,q,u=v2.scalar.geometry(c,log_q)
    rule=integration.Rule(ORDER,ORDER)
    charge(len(c)*rule.slots)
    nodes=tuple(torch.as_tensor(x,dtype=c.dtype) for x in integration.quadrature(rule))
    wi,w,fifth=integration.slope_rule(q,u,n,v,nodes,rule.measure)
    weights=torch.stack((w,w*fifth),1)
    h=wi+v[:,None,:]
    slope=(h@u)/(h@n[:,:,None])
    sx,sy=slope.unbind(2)
    score=torch.stack((sx.square()-sy.square(),2*sx*sy),1)/log_q.exp()[:,None,None]
    weighted=weights[:,:,None,:]*score[:,None]
    mass=weights.sum(2)
    dmass=weighted.sum(3)
    local=wi@v2.base.reflection_frame(n,v,u)
    basis=integration.harmonics(local,v2.teacher.polynomials())
    m=(weights@basis)/mass[...,None]
    dm=(weighted@basis[:,None]-m[:,:,None]*dmass[...,None])/mass[:,:,None,None]
    require(float(dm[:,:,0,36:].abs().max())<1e-8 and
            float(dm[:,:,1,:36].abs().max())<1e-8,'Anchor reflection parity differs')
    diag,shear=dm[:,:,0,:36],dm[:,:,1,36:]
    split=torch.stack(((diag+shear)/2,(diag-shear)/2),2)
    mass0=dmass[:,0,0]/mass[:,0]
    odds=dmass[:,1,0]/mass[:,1]-(dmass[:,0,0]-dmass[:,1,0])/(mass[:,0]-mass[:,1])
    result=torch.cat((mass0[:,None],odds[:,None],split.flatten(1)),1)
    require(bool(torch.isfinite(result).all()),'Nonfinite first-order derivative teacher')
    return result


def build_table(charge):
    scalar=v2.numeric(v2.scalar.ANCHOR_ROOT/'anchor.npz')
    c,log_q=(torch.from_numpy(scalar[k]) for k in ('cosine','log_q'))
    cg,qg=torch.meshgrid(c,log_q,indexing='ij')
    def query(cosine,roughness):
        return torch.cat([physical_response(a,b,charge) for a,b in zip(cosine.split(8),roughness.split(8))])
    values=query(cg.flatten(),qg.flatten()).reshape(SIZE,SIZE,-1)
    spin=(1-c.square()).sqrt()
    spin=spin/(spin.square()+v2.model.SPIN_SCALE**2).sqrt()
    harmonics=torch.as_tensor(v2.base.ORDER[0])
    power=torch.stack(((harmonics-2).abs(),harmonics+2))
    coeff=values[:,:,2:].reshape(SIZE,SIZE,2,2,36)
    coeff[:-1]/=spin[:-1,None,None,None,None].pow(power)
    values[:-1,:,:2]/=spin[:-1,None,None].square()

    good=int(torch.where(spin>=.5)[0][-1])
    high=power.reshape(-1)>=2
    packed=coeff.reshape(SIZE,SIZE,2,72)
    packed[good+1:,:,:,high]=packed[good:good+1,:,:,high].clone()
    leading=power.reshape(-1)==1
    near=[]
    for sine in (.001,.002):
        response=query(torch.full_like(log_q,(1-sine**2)**.5),log_q)
        u=sine/(sine**2+v2.model.SPIN_SCALE**2)**.5
        near.append((response[:,:2]/u**2,response[:,2:].reshape(SIZE,2,72)[:,:,leading]/u))
    values[-1,:,:2]=(4*near[0][0]-near[1][0])/3
    packed[-1,:,:,leading]=(4*near[0][1]-near[1][1])/3
    require(bool(torch.isfinite(values).all()),'Nonfinite spline coefficients')
    return dict(cosine=c.numpy(),log_q=log_q.numpy(),table=values.numpy())


def checks(table,supplement):
    scalar=v2.numeric(v2.scalar.ANCHOR_ROOT/'anchor.npz')
    torch.manual_seed(6033)
    anchor=differential.CombinedAnchor(v2.model.ScalarAnchor(**scalar),v2.model.ScalarAnchor(**table))
    net=differential.DifferentialMoments(anchor).double()
    group=supplement['groups']=='exact_isotropic'
    items=tuple(x[group] for x in fit.get_items(supplement,torch.float64))
    p,j=v2.v1.automatic_jacobian(net,items)
    t,k=(torch.from_numpy(supplement[name][group]) for name in ('values','jacobian'))
    dev=v2.v1.describe(j[:,:144,3:5],k[:,:144,3:5],.25)
    mass=v2.v1.describe(j[:,144:,3:5],k[:,144:,3:5],.03)
    z=items[0].new_zeros((len(items[0]),5))
    n,v,q,u=v2.teacher.physical_state(*items,z)
    q=torch.eye(2,dtype=q.dtype)*q.diagonal(dim1=1,dim2=2).mean(1)[:,None,None]
    direction=q[:,0,0,None,None]*q.new_tensor([[0.,1.],[1.,0.]])
    before,gradient=torch.func.jvp(lambda a:torch.cat(net.physical(n,v,a,u),1),(q,),(direction,))
    with torch.no_grad():
        for parameter in net.map.parameters():
            parameter.add_(.03)
    after,modified=torch.func.jvp(lambda a:torch.cat(net.physical(n,v,a,u),1),(q,),(direction,))
    require(torch.equal(before,after) and torch.equal(gradient,modified),'Learned term leaks into isotropic opening')
    require(bool(torch.isfinite(gradient).all()) and float(gradient.norm())>1e-5,'Physical opening missing')
    witness=symmetry(net)
    return dict(trace_free=dev,mass_trace_free=mass,symmetry=witness,passed=dev['p95']<=.20 and mass['p95']<=.12)


def load_verified(output):
    receipt=json.loads((output/'receipt.json').read_text())
    require(receipt['passed'] and receipt['directions']==MAX_DIRECTIONS and
            receipt['table_sha256']==v2.v1.digest(output/'first-order.npz'),'First-order table not admitted')
    return v2.numeric(output/'first-order.npz'),dict(path=str(output),**receipt)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--decision',type=Path,required=True)
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))==4,'Expected four CPU cores')
    require(args.decision.is_file(),'Conditional execution needs completed first-candidate evidence')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    root,_,supplement,parent=v4.authenticate()
    args.output.mkdir()
    v2.v1.write(args.output/'configuration.json',dict(base=v4.BASE,output=str(args.output),order=ORDER,
        shape=[SIZE,SIZE],polar_probes=[.001,.002],max_directions=MAX_DIRECTIONS,
        execution_decision_sha256=v2.v1.digest(args.decision),
        source_sha256=v2.v1.digest(Path(__file__)),differential_sha256=v2.v1.digest(Path(differential.__file__)),
        anchor=parent['anchor'],teacher_sha256=v2.v1.digest(root/'teacher/targets.npz'),
        validation='V3 exact-isotropic fitting labels'))
    start=monotonic()
    directions=0
    def charge(n):
        nonlocal directions
        directions+=n
        require(directions<=MAX_DIRECTIONS and directions<=300_000_000,'Anchor teacher cap')
    try:
        data=build_table(charge)
        require(directions==MAX_DIRECTIONS,'Unexpected derivative teacher count')
        path=args.output/'first-order.npz'
        np.savez(path,**data)
        result=checks(data,supplement)
        v2.v1.write(args.output/'receipt.json',dict(directions=directions,seconds=monotonic()-start,
            table_sha256=v2.v1.digest(path),**result))
    except BaseException as exc:
        v2.v1.write(args.output/'failure.json',dict(error=repr(exc),directions=directions,seconds=monotonic()-start))
        raise


if __name__=='__main__':
    main()
