"""Focused CPU checks for smooth, covariant Gram conditioning."""
import json

import torch

from experiments import fit_sphere_anchored_moments as v2
from experiments.sphere_moment_fixture import symmetry
from scientific_variants.sphere_conditioned_moments import ConditionedMoments, gram_action, RIDGE


def rank_witness():
    d=torch.float64
    slots=torch.tensor([0,0,8,8])
    values=torch.tensor([[0.,0.,0.,0.,0.,0.,0.,0.],
                         [1.,0.,.5,1e-10,.25,-.5,.125,-.25]],dtype=d)
    vector=torch.tensor([[.3,.2,-.6,.5,-.7,.8,.1,.4],
                         [-.2,.3,.4,-.6,.3,.2,.1,-.2]],dtype=d)
    def fn(x):
        bb=torch.view_as_complex(x.reshape(len(x),4,2))
        coeff=bb.new_zeros(len(bb),1,36).index_add(2,slots,bb[:,None])
        return gram_action(bb,coeff,slots)
    y,j=torch.func.jvp(fn,(values,),(vector,))
    exact=(fn(values+1e-6*vector)-fn(values-1e-6*vector))/(2e-6)
    discrepancy=float((j-exact).abs().max())
    assert torch.isfinite(j).all() and discrepancy<1e-8
    b=torch.view_as_complex(values.reshape(len(values),4,2))
    for slot in (0,8):
        m=torch.view_as_real(b[:,slots==slot]).transpose(1,2)
        g=m@m.transpose(1,2)+RIDGE**2*torch.eye(2,dtype=d)
        eig,u=torch.linalg.eigh(g)
        expected=(u*eig.rsqrt()[:,None])@u.transpose(1,2)@m.sum(-1,keepdim=True)
        expected*=torch.sqrt(g.diagonal(dim1=1,dim2=2).mean(-1))[:,None,None]
        assert torch.allclose(torch.view_as_real(y[:,0,slot]),expected.squeeze(-1),atol=1e-12,rtol=0)
    return discrepancy


def scalar_derivative(original,candidate):
    c=torch.tensor([.009,.7,.999999,1.],dtype=torch.float64)
    l=torch.tensor([.041,.5,.1,.5],dtype=c.dtype).log()*2
    n,v,q,u=v2.scalar.geometry(c,l)
    delta=q[:,0,0,None,None]*q.new_tensor([[0.,1.],[1.,0.]])
    def f(net):
        return torch.func.jvp(lambda x: torch.cat(net.physical(n,v,x,u),1),(q,),(delta,))
    a,j=f(original)
    b,k=f(candidate)
    assert torch.equal(a,b) and torch.allclose(j,k,atol=1e-12,rtol=0)
    assert k.norm()>1e-5
    return float((j-k).abs().max())


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(6033)
    data=v2.numeric(v2.scalar.ANCHOR_ROOT/'anchor.npz')
    original=v2.model.AnchoredMoments(v2.model.ScalarAnchor(**data)).double()
    candidate=ConditionedMoments(v2.model.ScalarAnchor(**data)).double()
    candidate.load_state_dict(original.state_dict())
    result=dict(rank_jvp_fd_max=rank_witness(),
                exact_scalar_derivative_delta=scalar_derivative(original,candidate),
                symmetry=symmetry(candidate))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
