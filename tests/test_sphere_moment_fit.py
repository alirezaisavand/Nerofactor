"""Small CPU checks. No teacher fitting or geometry updates."""
from time import perf_counter
from unittest.mock import patch

import torch

from experiments import fit_sphere_moments as run
from experiments.sphere_moment_fixture import symmetry
from scientific_variants import sphere_moment_teacher as t
from scientific_variants import sphere_moments as p


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(6033)
    fit,cells = run.cases(32,0,6)
    held,reserved = run.cases(32,1,7)
    assert not set(map(tuple,cells)) & set(map(tuple,reserved))
    model=p.Moments().double()
    print('Gauge and derivative fixture',symmetry(model),flush=True)

    # The normal-incidence isotropic law has only m=0 in its local frame.
    eye=torch.eye(3,dtype=torch.float64)[None]
    n=eye[:,:,2]
    q=torch.eye(2,dtype=torch.float64)[None]*.25
    work=[]
    hot=perf_counter()
    value=t.integrate(n,n,q,eye[:,:,:2],32,work.append)
    target=t.integrate(n,n,q,eye[:,:,:2],48,work.append,independent=True)
    print('Polar physical reference max difference',float((value-target).abs().max()),flush=True)
    assert float((value-target).abs().max())<.001
    assert torch.count_nonzero(value[0,:144].reshape(2,72)[:,:36][:,p.ORDER[0]!=0].abs()>1e-11)==0
    assert 0<value[0,145]<=value[0,144]
    assert torch.count_nonzero(t.integrate(n,-n,q,eye[:,:,:2],8,work.append))==0

    stresses=run.stress_cases()
    items=tuple(torch.cat((a[:2],b[[5,6,8]])) for a,b in zip(held,stresses))
    axes=torch.arange(5).expand(5,5).T
    coarse=lambda *a:t.integrate(*a,16,work.append)
    pred=lambda *a:run.predict(model,*a)
    expected,k=run.query(items,axes,run.STEP,coarse)
    assert work[-1]==len(items[0])*4*16**2
    assert torch.isfinite(k).all() and k[:,:144,:2].norm()>0
    p0,j0=run.automatic_jacobian(model,items)
    # Verify AD against centered perturbations independently of teacher quality.
    p1,j1=run.stencils(items,axes,1e-5,pred)
    print('Autograd vs centered absolute max',float((j0-j1).abs().max()),flush=True)
    assert torch.equal(p0,p1) and (j0-j1).abs().max()<1e-6
    assert torch.isfinite(j0).all() and j0[:,:144,2:].norm()>0
    model.map.requires_grad_(True)
    pred0,predj=run.stencils(items,axes,run.STEP,pred)
    loss=run.loss_value(pred0,predj,expected,k)
    loss.backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in model.map.parameters())
    assert run.light_descent(expected,k,expected,k,expected.roll(1,0))['wrong_or_flat']==0
    model.map.requires_grad_(False)
    with torch.no_grad(), patch.dict(run.LIMITS,held_order=8,fine_order=10,convergence_states=18):
        reports,capture=run.evaluate(model,tuple(a[:3] for a in held),stresses,work.append)
    assert capture['independent_fine'][3].shape==(18,146,5)
    assert len(reports['independent_fine']['historical_grazing_normal'])==2
    assert reports['precision_and_gauge']['gauge']['maximum']<1e-10

    many=tuple(v[:8] for v in fit)
    state=t.physical_state(*many,many[0].new_zeros((8,5)))
    hot=perf_counter()
    for _ in range(3):
        t.integrate(*state,32,work.append)
    elapsed=perf_counter()-hot
    print('FP64 teacher directions/second',3*8*4*32**2/elapsed)
    hot=perf_counter()
    t.integrate(*state,64,work.append,independent=True)
    print('Independent FP64 directions/second',8*4*64**2/(perf_counter()-hot))
    print('Teacher directions exercised',sum(work))
    print('PASS: disjoint cells, physical reference and support, JVP, derivative loss and known-light sign')


if __name__=='__main__':
    main()
