import numpy as np
import torch

from benchmarks import geometry_appearance_gate26 as g
from scientific_variants import geometry_appearance_gate27 as m


def fixtures():
    fields=torch.tensor([[.16,-.24,.33,*g.view(29,73),.34,.17],
                         [-.13,.07,.61,*g.view(63,102),.45,.12]],dtype=torch.float64)
    f0=torch.tensor([.126,.083,.08],dtype=torch.float64)
    return fields,f0


def test_fresh_native_decoder_parity_and_count():
    a=m.lighting_decoder(611)
    b=m.lighting_decoder(611)
    assert all(torch.equal(a.state_dict()[k],v) for k,v in b.state_dict().items())
    assert sum(x.numel() for x in a.parameters())==170246
    y=a(torch.zeros(3,144))
    assert y.shape==(3,3) and (y>0).all() and (y<=1).all()


def test_zero_tensor_gives_exact_radial_features():
    rows,_=fixtures()
    rows[:,7]=rows[:,6]
    f,wo=m.frame_and_view(rows,torch.zeros(2,2,dtype=torch.float64))
    a=m.native_features('A',f,wo,rows[:,6:])
    b=m.native_features('B',f,wo,rows[:,6:])
    torch.testing.assert_close(a,b,rtol=0,atol=3e-8)
    assert a.shape==(2,144)


def test_exact_support_matches_independent_forward_and_gradient():
    rows,f0=fixtures()
    u=torch.tensor([[.032,-.014],[-.040,.02]],requires_grad=True,dtype=torch.float64)
    width=rows[:,6:]
    fake_light=lambda v: .32+.1*v.square()
    def torch_values(offset):
        frame,wo=m.frame_and_view(rows,offset)
        wi,w,f=m.slope_samples(frame,wo,width,8)
        return (m.kernel_weight(w,f,f0)*fake_light(wi)).sum(1).sum()
    def independent(offset):
        frames=g.transported(rows[:,:2].numpy(),0.)
        local=np.stack([g.transported(q[None],a)[0] for q,a in zip(offset,rows[:,2].numpy())])
        frame=frames@local
        wo=(frames@rows[:,3:6,None].numpy()).squeeze(2)
        value=0.
        for f,view,w in zip(frame,wo,width.numpy()):
            wi,weight,oh=g.slope_rule(view[None]@f,w,8)
            k=weight[...,None]*(f0.numpy()+(1-f0.numpy())*(1-oh[...,None])**5)
            value+=(k*(.32+.1*(wi@f.T)**2)).sum()
        return value
    value=torch_values(u)
    (j,)=torch.autograd.grad(value,u)
    v=u.detach().numpy()
    np.testing.assert_allclose(value.item(),independent(v),atol=1e-12)
    h=1e-5
    numeric=[(independent(v+h*d)-independent(v-h*d))/(2*h) for d in np.eye(4).reshape(4,2,2)]
    np.testing.assert_allclose(j.detach().numpy().ravel(),numeric,rtol=2e-5,atol=1e-9)


def test_cached_incident_features_match_live_preparation():
    rows,f0=fixtures()
    width=rows[:,6:]
    u=torch.zeros(2,2,dtype=torch.float64)
    decoder=m.lighting_decoder(611)
    frame,wo=m.frame_and_view(rows,u)
    wi,w,f=m.slope_samples(frame,wo,width,4)
    cached=m.integrate_learned(decoder,m.sh(wi),m.kernel_weight(w,f,f0))
    energy=m.kernel_weight(w,f,f0).sum(1).float()
    torch.testing.assert_close(cached,m.predict(decoder,'D',rows,u,energy,f0,4),rtol=0,atol=0)
    assert torch.isfinite(m.physical_features(wi,w,f)).all()


def test_asymmetric_light_has_matching_mean_and_nonzero_quadrupole():
    import json
    from benchmarks import geometry_appearance_gate27 as p
    l1=json.loads(p.GATE26.read_text())['lights']['L1']
    l2=p.asymmetric(l1)
    def coefficients(light):
        axes=np.array([x['axis'] for x in light['lobes']])
        colors=np.array([x['RGB'] for x in light['lobes']])
        mean=np.array(light['ambient'])+colors.sum(0)/130
        q=np.einsum('kc,ki,kj->ijc',colors,axes,axes)-np.eye(3)[:,:,None]*colors.sum(0)/3
        return mean,q
    a,q1=coefficients(l1);b,q2=coefficients(l2)
    np.testing.assert_allclose(a,b,atol=1e-15)
    assert np.linalg.norm(q1)<1e-12 and np.linalg.norm(q2)>1
    assert all(a['axis']==b['axis'] and a['power']==b['power'] for a,b in zip(l1['lobes'],l2['lobes']))


def test_joint_information_resolves_rank_deficient_nuisance():
    from experiments.analyze_geometry_appearance_gate27 import projected_information, profile_gain
    nuisance=np.array([[1.,2.],[0,0],[0,0.]])
    normal=np.eye(3)[:,:2]
    j=projected_information(normal,nuisance)
    assert j['nuisance_rank']==1
    np.testing.assert_allclose(j['projected_normal_singular'],[1,0],atol=1e-15)
    x=np.array([[.1,.3,.2],[.13,.1,.2]])
    best,gain=profile_gain(x,x,2.2*x,[-.35,.35])
    np.testing.assert_allclose(gain,1.2,atol=1e-8)
    assert best<1e-14


def test_toy_stencils_keep_undefined_and_score_gradients():
    from experiments.analyze_geometry_appearance_gate27 import score_gradients, recovery
    from experiments.geometry_appearance_gate26 import stencil
    h=.002
    offsets=np.concatenate([stencil(center,h) for center in ([0.,0.],[.04,0.],[.06,.05])])
    y=np.tile(np.column_stack((.2*offsets,np.zeros(len(offsets))))[None]+.05,(2,1,1))
    eligible=np.array([[True,True,False],[False,False,False]])
    scored=score_gradients(y,y,eligible,h,dict(centers_rad=[0,1,2],gradient_min_norm=1e-7,jacobian_min_norm=1e-6))
    assert scored['true_count']==1 and scored['resolved']==1 and scored['wrong_descent']==0
    assert scored['loss_cosine']['median']>=1-1e-10
    assert recovery(np.zeros((2,2)),np.array([[True,False],[True,True]]),[0,.04],[[0,0]])['omitted']==1
