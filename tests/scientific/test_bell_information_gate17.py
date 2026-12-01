from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from benchmarks import bell_information_gate17 as m
from benchmarks.donut_recovery_v1 import numeric
from experiments import bell_information_gate17 as adapter
from scientific_variants.bell_information_preconditioner_gate17 import (
    decode, encode, frame_map, information, neighbors, photo_correction, unpack,
)
from scientific_variants.donut_tensor_d8 import brdf, frame
from scientific_variants.donut_tensor_initialization_d9 import ambient_from_start


def test_log_coordinates_and_gradient_at_isotropy_and_near_bounds():
    scale=m.POLICY['physical_scale']
    q=torch.tensor([[[.12,0.],[0.,.12]],[[.00160001,0.],[0.,.99999999]]],dtype=torch.float64)
    x=encode(q,scale).requires_grad_()
    torch.testing.assert_close(decode(x,scale),q,atol=5e-14,rtol=0)
    j=torch.autograd.functional.jacobian(lambda z: encode(decode(z,scale),scale),x).reshape(6,6)
    torch.testing.assert_close(j,torch.eye(6,dtype=q.dtype),atol=2e-12,rtol=0)


def test_photometric_cotangent_through_ambient_and_unchanged_prior():
    scale=m.POLICY['physical_scale']
    normal=torch.tensor([[0.,0.,1.]],dtype=torch.float64)
    tangent=frame(normal)
    params=torch.tensor([[.13,-.19,.3,.04,-.2,.4]],dtype=torch.float64,requires_grad=True)
    scalar=torch.tensor(.6,dtype=torch.float64,requires_grad=True)
    q=ambient_from_start(params,tangent)
    weight=torch.tensor([[[.3,-.7],[-.7,.9]]],dtype=torch.float64)
    photo=(q*weight).sum()*scalar
    prior=q.square().sum()+scalar.square()
    basic=torch.autograd.grad(photo+prior,(params,scalar),retain_graph=True)
    noop,_=photo_correction(photo,q,q.new_zeros((1,3,3)),scale)
    for x,y in zip(torch.autograd.grad(photo+prior+noop,(params,scalar),retain_graph=True),basic):
        assert torch.equal(x,y)
    p=torch.diag(q.new_tensor([1.2,.8,1.3]))[None]
    correction,_=photo_correction(photo,q,p-torch.eye(3,dtype=q.dtype),scale)
    assert correction.item()==0
    actual=torch.autograd.grad(photo+prior+correction,(params,scalar),retain_graph=True)
    z=encode(q,scale)
    local_photo=(decode(z,scale)*weight).sum()*scalar.detach()
    gz,=torch.autograd.grad(local_photo,z,retain_graph=True)
    expected,=torch.autograd.grad(prior+(z*(p@gz.detach()[...,None]).squeeze(-1)).sum(),params)
    torch.testing.assert_close(actual[0],expected,atol=1e-13,rtol=0)
    assert torch.equal(actual[1],basic[1])


def test_information_matches_explicit_schur_and_is_gauge_covariant():
    rng=np.random.default_rng(7)
    j=torch.from_numpy(rng.normal(size=(3,3,7))*.02)
    residual=torch.from_numpy(rng.normal(size=(3,3))*.03)
    adjust,summary=information(j,residual,m.POLICY)
    eps=m.POLICY['charbonnier_epsilon']
    h=[]
    for r,d in zip(residual,j):
        s=(r@r+eps).sqrt()
        h.append(d.T@(torch.eye(3,dtype=r.dtype)/s-r[:,None]*r[None]/s**3)@d)
    gram=torch.stack(h).mean(0)
    lam=summary['nuisance_damping']
    explicit=gram[:3,:3]-gram[:3,3:]@torch.linalg.solve(gram[3:,3:]+lam*torch.eye(4,dtype=j.dtype),gram[3:,:3])
    np.testing.assert_allclose(summary['projected_eigenvalues'],torch.linalg.eigvalsh(explicit).numpy(),rtol=1e-12,atol=1e-13)
    assert min(summary['gains'])>=2/3 and max(summary['gains'])<=3/2
    n=j.new_tensor([[0.,0.,1.]])
    u=frame(n)
    a=.81
    v=u@j.new_tensor([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    t=frame_map(n,n,u,v)[0]
    changed=torch.cat((j[:,:,:3]@t.T,j[:,:,3:]),-1)
    q,_=information(changed,residual,m.POLICY)
    torch.testing.assert_close(q,t@adjust@t.T,rtol=0,atol=1e-13)
    zeros,info=information(torch.zeros_like(j),residual*0,m.POLICY)
    assert zeros.count_nonzero()==0 and info['unresolved']==3
    _,weight=neighbors(n,n,n,-n,m.POLICY)
    assert weight.item()==0


def test_fixed_direction_tensor_rgb_jacobian_matches_finite_difference():
    x=torch.tensor([[-7.,.2,-.1,6.,7.,8.,5.]],dtype=torch.float64,requires_grad=True)
    n=x.new_tensor([[0.,0.,1.]])
    u=frame(n)
    wi=torch.nn.functional.normalize(x.new_tensor([[[.2,.3,1.],[-.4,.1,1.],[.8,-.2,1.]]]),dim=-1)
    wo=torch.nn.functional.normalize(x.new_tensor([[.14,-.2,1.]]),dim=-1)
    weight=x.new_tensor([[[.04,.1,.05],[.17,.15,.1],[.3,.22,.35]]])

    def rgb(z):
        q=decode(z[:,:3],m.POLICY['physical_scale'])
        d,s=brdf(q,u,n,wo,wi,z[:,3:6]*.05,z[:,-1:]*.05)
        return ((d+s)*weight).sum(1)

    jacobian=torch.autograd.functional.jacobian(rgb,x).reshape(3,7)
    columns=[((rgb(x.detach()+v*1e-5)-rgb(x.detach()-v*1e-5))/(2e-5)).flatten()
             for v in torch.eye(7,dtype=x.dtype)]
    torch.testing.assert_close(jacobian,torch.stack(columns,dim=-1),rtol=1e-8,atol=1e-10)


def test_native_dispatch_separates_probe_and_reuses_gate16_update():
    code=adapter.trainer_source()
    compile(code,'gate17-test','exec')
    before=code.index('acquisition.refresh_information(step,shader,pp,pool,tracer)')
    after=code.index('with acquisition.sampling_step(step,torch):',before)
    assert before<after<code.index('information_correction(step,photo',after)<code.index('loss.backward()',after)
    acq=object.__new__(adapter.Acquisition)
    acq.f={'information_policy':m.POLICY}
    acq.refresh_information(0,None,None,None,None)
    assert acq.information_correction(0,None,None,None,None) is None
    assert code.count('optimizer.step()')==1 and code.count('for step in range(10000):')==1


def test_probe_observer_refresh_and_gradient_in_cpu_fixture(monkeypatch,tmp_path):
    from experiments.analyze_bell_information_gate17 import verify_information

    three=np.array([[[0.,0.,0.],[.005,0.,0.],[0.,.005,0.]]])
    normal=np.tile([0.,0.,1.],(1,3,1))
    outgoing=np.array([[[0.,0.,1.],[.6,0.,.8],[0.,.6,.8]]])
    target=np.full_like(outgoing,.03)
    monkeypatch.setattr(m,'probe_inputs',lambda *args:(three,normal,outgoing,target))
    monkeypatch.setattr(m,'read',lambda _:{'clusters':[{'rows':[1,2,3]}]})
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    tracer=SimpleNamespace(trace=lambda p,d:(p,d,p[...,0]*0+11))
    anchor=torch.from_numpy(three[0])
    n=torch.from_numpy(normal[0])
    residual=torch.zeros((3,6),dtype=anchor.dtype,requires_grad=True)

    def predict(points,normals):
        u=frame(normals)
        return (ambient_from_start(residual,u),u,points.new_full((3,3),.4),points.new_full((3,1),.3))

    p=dict(m.POLICY,grid=8,refresh_steps=[500])
    work=dict(fitting_view_pairs=3,incident_shadow_directions=3*8**2,refreshes=1,correction_batches_max=1)
    f=dict(information_policy=p,information_work=work,lights={'L1':m.g15.LIGHTS['L1']})
    obs=adapter.InformationObserver(f,tmp_path,SimpleNamespace(file=lambda _:None),anchor,None,tracer)
    obs.refresh(500,SimpleNamespace(predict_tensor=predict))
    q,*_=predict(anchor,n)
    photo=q.square().sum()
    correction=obs.correction(500,photo,q,anchor,n)
    g,=torch.autograd.grad(photo+correction,residual)
    assert correction.item()==0 and torch.isfinite(g).all()
    result=obs.finish()
    assert result['covered_exposures']==3
    assert result['visible_directions_by_observation']==[[64]*3]
    monkeypatch.setattr(m,'read',lambda path:result if path.name=='information.json' else {'clusters':[{'rows':[1,2,3]}]})
    assert verify_information(tmp_path,{'information':{'policy':p}},f)==result


def test_single_role_held_replay_on_existing_files():
    original=m.prior()
    root=Path(original['host_output'])/'held'
    camera=m.HELD[0]
    for light in m.ROLES:
        archived=numeric(root/f'{light}-camera-{camera}.npz')
        index=m.g16.ROLES[light].index(m.CONTROL)

        def fetch(ids,grid,kind):
            z=numeric(root/f'{light}-{camera}-{kind}-{grid}.npz')
            return dict(z,components=z['components'][:,index:index+1])

        state,refined,gates=adapter.solve(archived['pixels'],fetch,m.ROLES[light],0)
        assert refined==[] and all(x['passed'] for x in gates[m.ARM].values())
        np.testing.assert_array_equal(state['components'],archived['components'][:,:,index:index+1])
