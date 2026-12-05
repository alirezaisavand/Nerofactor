"""Focused CPU checks for the SPD support and representation boundaries."""
import math

import torch
from torch.nn import functional as F

from scientific_variants import donut_tensor_d8 as spd
from scientific_variants import geometry_spd_appearance_gate28 as m


def test_aligned_moments_preserve_tensor_gauge_and_axis_labels():
    n=F.normalize(torch.tensor([[.2,-.6,1.]],dtype=torch.double),dim=-1)
    v=F.normalize(torch.tensor([[.7,.3,1.]],dtype=torch.double),dim=-1)
    u=spd.frame(n)
    widths=n.new_tensor([[.15,.68]])
    q=torch.diag_embed(widths.square())
    theta=.43
    r=n.new_tensor([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
    swap=n.new_tensor([[0.,-1.],[1.,0.]])
    rule=m.Rule(8,6)
    slots=[]
    b=m.moments(q,u,n,v,rule,charge=slots.append)
    for x,t in ((r.T@q@r,u@r),(torch.diag_embed(widths.flip(-1).square()),u@swap),(q,-u)):
        got=m.moments(x,t,n,v,rule,charge=slots.append)
        for first,second in zip(b,got):
            torch.testing.assert_close(first,second,atol=2e-12,rtol=2e-12)
    assert sum(slots)==4*rule.slots


def test_zero_lower_support_and_finite_polar_isotropic_gradient():
    n=torch.tensor([[0.,0.,1.]]*4,dtype=torch.double,requires_grad=True)
    v=torch.tensor([[0.,0.,1.],[0.,0.,-1.],[1.,0.,0.],[1.,0.,1e-8]],dtype=torch.double)
    v=F.normalize(v,dim=-1)
    logits=torch.zeros((4,6),dtype=n.dtype,requires_grad=True)
    u=spd.frame(n)
    q=spd.ambient_q(logits,u,initial_width=m.INITIAL_WIDTH)
    rule=m.Rule(8,6)
    slots=[]
    moments,mass=m.moments(q,u,n,v,rule,charge=slots.append)
    assert sum(slots)==4*rule.slots
    assert torch.count_nonzero(mass[1:3]) == torch.count_nonzero(moments[1:3]) == 0
    assert (mass[[0,3],0]>0).all()
    # Piecewise derivatives in the zero-support branch and finite one-sided
    # behavior next to its boundary. The horizon itself has no two-sided claim.
    derivative=torch.autograd.grad(moments.square().sum()+mass.sum(),(n,logits))
    assert all(torch.isfinite(x).all() and torch.count_nonzero(x[1:3])==0 for x in derivative)
    assert derivative[1][0].norm()>.01
    exported=m.physical_export(q,u)
    assert not exported['orientation_defined'].any()
    torch.testing.assert_close(exported['major'],torch.full_like(exported['major'],m.INITIAL_WIDTH))
