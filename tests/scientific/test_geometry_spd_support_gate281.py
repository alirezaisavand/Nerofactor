"""Check the shape and derivative of the support-aware gauge blend."""
import torch

from scientific_variants import geometry_spd_appearance_gate28 as prior
from scientific_variants import geometry_spd_support_gate281 as support


def test_blend_endpoints_have_zero_slope():
    p=torch.tensor([[.02,0.],[.05,0.],[.08,0.]],dtype=torch.double,requires_grad=True)
    value=support.blend_weight(p)
    grad=torch.autograd.grad(value.sum(),p)[0]
    torch.testing.assert_close(value[[0,2]],torch.tensor([0.,1.],dtype=p.dtype))
    assert abs(grad[[0,2]]).max()<1e-10 and grad[1,0]>0


def test_mixed_and_back_facing_counts_and_gradients():
    rule=prior.Rule(6,4)
    basis=torch.eye(3,dtype=torch.double).expand(2,-1,-1)
    q=torch.diag_embed(basis.new_tensor([[.1,.2],[.1,.2]])).requires_grad_()
    v=basis.new_tensor([[.04,0.,(1-.04**2)**.5],[0.,0.,-1.]]).requires_grad_()
    charges=[]
    features,mass=support.moments(q,basis[:,:,:2],basis[:,:,2],v,rule,charge=charges.append)
    assert sum(charges)==192
    assert (mass[0]>0).all() and features[1].count_nonzero()==mass[1].count_nonzero()==0
    for grad in torch.autograd.grad(features.square().sum()+mass.sum(),(q,v)):
        assert torch.isfinite(grad).all() and grad[1].count_nonzero()==0
