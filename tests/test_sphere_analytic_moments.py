"""CPU checks of gauge covariance and the quadratic remainder."""
import json

import torch

from experiments import evaluate_sphere_analytic_moments as run


def main():
    torch.set_num_threads(4)
    anchor,_=run.inputs()
    score={}
    for key in run.analytic.ARMS:
        net=run.analytic.AnalyticMoments(anchor,key).double()
        score[key]=run.v2.v1.precision_and_gauge(net,run.v2.v1.stress_cases())
        assert score[key]['gauge']['maximum']<1e-10
        assert score[key]['fp32_normal']['p95']<=.035

    n,v,q,u=run.v2.scalar.geometry(torch.tensor([.1,.9,1.],dtype=torch.float64),
                                   torch.tensor([-2.,-1.,-1.],dtype=torch.float64))
    delta=q[:,0,0,None,None]*q.new_tensor([[.2,.3],[.3,-.2]])
    a,b=(run.analytic.AnalyticMoments(anchor,key).double() for key in ('first','covariance'))
    def get(model,q):
        return torch.cat(model.physical(n,v,q,u),1)
    x,j=torch.func.jvp(lambda q:get(a,q),(q,),(delta,))
    y,k=torch.func.jvp(lambda q:get(b,q),(q,),(delta,))
    assert torch.equal(x,y) and torch.allclose(j,k,atol=1e-12,rtol=0) and float(j.norm())>1e-6
    remainder=float((get(b,q+delta)-get(a,q+delta)).abs().max())
    assert remainder>1e-7
    print(json.dumps(dict(gauge_and_precision=score,first_order_delta=float((j-k).abs().max()),
                          finite_anisotropy_remainder=remainder),indent=2))


if __name__=='__main__':
    main()
