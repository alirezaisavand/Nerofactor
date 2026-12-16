"""Bounded CPU checks. No optimization, new rendering or teacher fitting."""
from copy import deepcopy
import json
import math
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from experiments import fit_sphere_anchored_moments as fit
from experiments import prepare_sphere_scalar_anchor as scalar
from experiments.sphere_moment_fixture import perf, symmetry
from scientific_variants import sphere_anchored_moments as anchor
from scientific_variants import sphere_moments as base


def spline_check(table):
    grid = anchor.ScalarAnchor(**table)
    c = grid.cosine[torch.tensor([1,11,27,49,62,63])]
    q = grid.log_q[torch.tensor([1,61,33,29,41,22])]
    gradients = []
    for direction in (0,1):
        tangent = tuple(torch.full_like(c,float(i==direction)) for i in (0,1))
        def f(c,q):
            return grid(c,q)
        def gap(eta):
            plus = torch.func.jvp(f, (c+eta*tangent[0],q+eta*tangent[1]),tangent)[1]
            minus = torch.func.jvp(f, (c-eta*tangent[0],q-eta*tangent[1]),tangent)[1]
            return float((plus-minus).abs().max())
        initial,final = gap(1e-8),gap(1e-11)
        gradients.append(final)
        assert final < 1e-4 and final<=.002*initial+1e-9
    return gradients


def scalar_check(net):
    c = torch.tensor([.019,.72,1.],dtype=torch.float64)
    width = torch.tensor([.041,.50,.50],dtype=c.dtype)
    n,v,q,u = scalar.geometry(c,width.log()*2)
    before = net.physical(n,v,q,u)
    changed = deepcopy(net)
    with torch.no_grad():
        for p in changed.map.parameters():
            p.add_(.07)
    after = changed.physical(n,v,q,u)
    assert all(torch.equal(a,b) for a,b in zip(before,after))
    shear = q[:,0,0,None,None]*q.new_tensor([[0.,1.],[1.,0.]])
    def features(q):
        return net.physical(n,v,q,u)[0]
    grad = torch.func.jvp(features,(q,),(shear,))[1]
    altered = torch.func.jvp(lambda q:changed.physical(n,v,q,u)[0],(q,),(shear,))[1]
    assert torch.isfinite(grad).all() and float((grad-altered).norm())>1e-4
    return (grad-altered).norm(dim=1).tolist()


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(6033)
    data = fit.numeric(scalar.ANCHOR_ROOT/'anchor.npz')
    net = anchor.AnchoredMoments(anchor.ScalarAnchor(**data)).double()
    metrics = dict(knot_gradient_jump=spline_check(data),
                   learned_first_order=scalar_check(net),gauge=symmetry(net))
    fit.audit_inputs()
    teacher = fit.numeric(fit.ARCHIVE/'training-targets.npz')
    dev = fit.numeric(fit.ARCHIVE/'held-evidence.npz')
    reserve = fit.reserved_cells(teacher['cells'],dev['held_cells'])
    assert len(reserve)==512
    assert set(map(tuple,reserve)).isdisjoint(map(tuple,np.concatenate((teacher['cells'],dev['held_cells']))))
    assert fit.rate(1,fit.LIMITS)==.0002 and fit.rate(500,fit.LIMITS)==.001
    assert np.isclose(fit.rate(30000,fit.LIMITS),.0001)

    items = tuple(torch.from_numpy(teacher[k][:64]).float() for k in ('frame','view','ambient'))
    axes = torch.from_numpy(teacher['axes'][:,:64])
    tape = fit.training_tape(deepcopy(net.anchor).float(),items,axes)
    p,k = (torch.from_numpy(teacher[key][:64]).float() for key in ('values','jacobian'))
    native = net.float()
    native.map.requires_grad_(True)
    samples = []
    for _ in range(5):
        native.zero_grad(set_to_none=True)
        start = perf_counter()
        loss = fit.loss(native,tape,p,k)
        loss.backward()
        samples.append(perf_counter()-start)
    assert bool(torch.isfinite(loss)) and all(torch.isfinite(p.grad).all() for p in native.map.parameters())
    metrics['unfitted_64_state_objective_backward_seconds'] = float(np.median(samples[1:]))
    native.map.requires_grad_(False)
    with patch.object(np,'math',math,create=True):
        old = perf(sizes=(512,))['points'][512]
        with patch.object(base,'Moments',lambda:anchor.AnchoredMoments(deepcopy(native.anchor))):
            new = perf(sizes=(512,),fitted=native)['points'][512]
    metrics['runtime_512_ms'] = dict(v1=old['median_total_ms'],v2=new['median_total_ms'])
    metrics['v2_over_v1'] = new['median_total_ms']['T']/old['median_total_ms']['T']
    metrics['verified_reserved_count'] = len(reserve)
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':
    main()
