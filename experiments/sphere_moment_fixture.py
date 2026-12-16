"""Synthetic CPU arithmetic only. No scene, fitted weights, image prediction or rendering."""
import inspect
import json
import math
from pathlib import Path
from textwrap import dedent
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from experiments import bench_geometry_spd_gate28 as bench
from scientific_variants import sphere_moments as p
from scientific_variants.geometry_tensor_ide_v1 import bind_method
from scientific_variants import geometry_spd_appearance_gate28 as ref

OFFICIAL=Path('/home/isavand/paper/evidence/nero-stage1-source-WHGIj1rs')


def fixture():
    # Last two rows explicitly outside the positive hemisphere. Row 4 is a gauge switch.
    n=F.normalize(torch.tensor([[0,0,1],[0,0,1],[.2,-.3,.9],[.2,.2,.95],
                                [-.4,.6,.7],[0,0,1],[0,0,1],[0,0,1]],dtype=torch.double),dim=1)
    ct=n.new_tensor([1,1,.5,.7,.012,.8,0,-.5])
    v=n*ct[:,None]+p.spd.frame(n)[:,:,0]*(1-ct.square()).sqrt()[:,None]
    s=torch.randn(len(n),6,dtype=n.dtype)*.28
    s[[0,2]]=0
    return n,v,s


def symmetry(net):
    n,v,s=fixture()
    probe=torch.randn(len(n),146,dtype=n.dtype)
    x=torch.cat((n,s),1).requires_grad_()

    def f(x,psi=0.,eta=1):
        normal=F.normalize(x[:,:3],dim=-1)
        a,b=math.cos(psi),math.sin(psi)
        tangent=p.spd.frame(normal)@x.new_tensor([[a,-b],[b,a]])
        return torch.cat(net(normal,v,x[:,3:],eta,tangent),1)

    def gradient(y):
        return torch.autograd.grad((y*probe).sum(),x)[0]

    y=f(x)
    gram=gradient(y)
    rot=f(x,.913)
    assert (y[6:]==0).all() and torch.isfinite(gram).all()
    assert (gram[6:]==0).all()
    # The extension has no two-sided derivative at zero.
    delta=torch.eye(9,dtype=x.dtype)*1e-6
    with torch.no_grad():
        fd=torch.stack([((f(x+d)-f(x-d))*probe).sum(1)/2e-6 for d in delta],1)
    az=gradient(rot)
    err=float((fd[:6]-gram[:6]).abs().max())
    gauge=float((y-rot).detach().abs().max())
    dg=float((gram-az).abs().max())
    assert err<2e-6 and gauge<1e-11 and dg<1e-10
    control=f(x,eta=0)
    assert torch.equal(y[[0,2]],control[[0,2]])
    scalar=gradient(control)
    common=float(abs((gram-scalar)[[0,2],3:6].sum(1)).max())
    opening=float((gram-scalar)[2,3:].norm())
    assert common<1e-10 and opening>1e-5
    test=p.masses(n.new_tensor([[-1000,1000],[1000,-1000],[.1,.3]]))
    assert torch.isfinite(test).all() and (test[:,1]<=test[:,0]).all() and (test>=0).all()
    return dict(cosine=(n*v).sum(1).tolist(),max_abs_FD=err,gauge_value=gauge,
                gauge_grad=dg,scalar_grad_delta=common,oblique_anisotropic_grad_delta=opening,
                nonpositive_rows_zero=2,zero_two_sided_FD=False)


def physical(net):
    # Pass physical moments through the rotation alone. No approximate fit.
    n,v,s=[a[:5] for a in fixture()]
    rule=ref.Rule(32,32)
    nodes=tuple(n.new_tensor(z) for z in ref.quadrature(rule))
    order,matrix=bind_method(ref.harmonic_polynomials.__wrapped__, [
        ("np.zeros_like(monomials)", "np.zeros_like(monomials,dtype=np.float64)")])()
    assert np.array_equal(bench.c.coefficients()[0],p.ORDER)
    poly=order,n.new_tensor(matrix)
    probe=torch.randn(len(n),146,dtype=n.dtype)
    budget=bench.Budget(2000000)

    def feature(x,kind):
        normal=F.normalize(x[:,:3],dim=1)
        u=p.spd.frame(normal)
        q=p.bandwidth(x[:,3:],u,1)
        if kind=='scipy':
            return torch.from_numpy(bench.independent_moments(q,u,normal,v,40,budget))
        ring,w,f=ref.slope_rule(q,u,normal,v,nodes,rule.measure)
        weights=torch.stack((w,w*f),1)
        mass=weights.sum(2)
        b=p.reflection_frame(normal,v,u)
        direct=kind=='world'
        harmonics=ref.harmonics(ring if direct else ring@b,poly)
        y=(weights@harmonics)/mass.clamp_min(1e-14)[:,:,None]
        if not direct:
            y=net.rotate(y,b)
        return torch.cat((y.flatten(1),mass),1)

    x=torch.cat((n,s),1).requires_grad_()
    out=feature(x,'local')
    world=feature(x,'world')
    grad=[torch.autograd.grad((z*probe).sum(),x)[0] for z in (out,world)]
    diff=float((out-world).detach().abs().max())
    jac=float((grad[0]-grad[1]).abs().max())
    assert diff<2e-9 and jac<2e-8
    # Independent SciPy moments in world coordinates. The physical integral has
    # finite quadrature error, particularly across a switch of sampling basis.
    with torch.no_grad():
        x=x.detach()
        base=feature(x,'scipy')
        delta=torch.eye(9,dtype=x.dtype)*1e-5
        fd=torch.stack([((feature(x+d,'scipy')-feature(x-d,'scipy'))*probe).sum(1)/2e-5
                        for d in delta],1)
    return dict(local_world_value=diff,local_world_gradient=jac,
                mass=out.detach()[:,-2:].tolist(),
                independent_abs_max=(base-out.detach()).abs().amax(1).tolist(),
                independent_projection_gradient_abs_max=(fd-grad[0]).abs().amax(1).tolist(),
                reference_nodes=dict(budget.work))


def adapted(parent):
    # Use the actual native body, direct/positional light, detach, display and occlusion.
    class Candidate(parent):
        def __init__(self,cfg):
            super().__init__(cfg)
            self.outer_light[0]=p.widen(self.outer_light[0])
            self.inner_light[0]=p.widen(self.inner_light[0])
            self.physical=p.Moments().float()
            self.tensor=torch.nn.Parameter(torch.zeros(6,256))
            self.bias=torch.nn.Parameter(torch.zeros(6))

    method=dedent(inspect.getsource(parent.forward))
    fg=method[method.index('    fg_uv ='):method.index('    specular_color =')]
    Candidate.forward=bind_method(parent.forward,[
        ('roughness = self.roughness_predictor(torch.cat([feature_vectors, points], -1))',
         'angular, mass = self.physical(normals, view_dirs, F.linear(feature_vectors,self.tensor,self.bias))'),
        ('reflective, roughness,','reflective, angular,'),
        ("'roughness': roughness,", "'roughness': torch.sqrt(torch.linalg.det(bandwidth(F.linear(feature_vectors, self.tensor, self.bias), frame(normals), 1)))[:,None],"),
        (fg,'    specular_ref = reflectance(mass,specular_albedo)\n')],reflectance=ref.reflectance,bandwidth=p.bandwidth,frame=p.spd.frame)
    Candidate.predict_specular_lights=bind_method(parent.predict_specular_lights,[
        ('ref_roughness = self.sph_enc(reflective, roughness)','ref_roughness = roughness')])
    Candidate.predict_diffuse_lights=bind_method(parent.predict_diffuse_lights,[
        ('light = self.outer_light(ref)','light = self.outer_light(torch.cat((ref,ref),-1))')])
    return Candidate


def perf(sizes=(512,8192,32768), fitted=None):
    with patch.object(bench.c,'NATIVE',OFFICIAL):
        native=bench.fixture_parent()
    models={}
    for label,cls in [('N',native),('G',bench.fixture_parent()),('T',adapted(native))]:
        torch.manual_seed(6033)
        models[label]=cls({})
    if fitted is not None:
        models['T'].physical.load_state_dict(fitted.state_dict())
    n,t=models['N'],models['T']
    identity={}
    torch.manual_seed(888)
    for name in ('outer_light','inner_light'):
        a,b=getattr(n,name),getattr(t,name)
        u=torch.randn(100,a[0].in_features)
        delta=(a(u)-b(torch.cat((u,u[:,-72:]),1))).abs().max().item()
        assert delta<1e-6
        identity[name]=[u.shape[1],b[0].in_features,delta]
    with torch.no_grad():
        test=F.normalize(torch.randn(16,3),dim=1)
        intermediate=t(test,test,test,torch.zeros(16,256),None,True)[-1]
        assert torch.allclose(intermediate['roughness'],torch.full((16,1),.25))
    runs={}
    for size in sizes:
        points=torch.randn(size,3)*.1
        features=(torch.randn(size,256)*.1).requires_grad_()
        normal=F.normalize(torch.randn(size,3),dim=1).requires_grad_()
        v=F.normalize(normal.detach()+torch.randn(size,3)*.8,dim=1)
        times={key:[] for key in models}
        for i in range(6 if size<32768 else 4):
            order=list(models)
            for key in order[i%3:]+order[:i%3]:
                model=models[key]
                model.zero_grad(set_to_none=True)
                normal.grad=features.grad=None
                start=perf_counter()
                y=model(points,normal,v,features,None)[0]
                mid=perf_counter()
                y.square().mean().backward()
                end=perf_counter()
                assert all(torch.isfinite(z).all() for z in (y,normal.grad,features.grad))
                if key=='T':
                    assert torch.isfinite(t.tensor.grad).all() and t.tensor.grad.norm()>0
                if i:
                    times[key].append([1000*(mid-start),1000*(end-mid)])
        med={k:float(np.median(np.sum(x,1))) for k,x in times.items()}
        runs[size]=dict(milliseconds_fwd_bwd=times,median_total_ms=med,T_over_G=med['T']/med['G'],
                        T_over_N=med['T']/med['N'],positive=int(((normal*v).sum(1)>0).sum()))
    return dict(duplicated_input_checks=identity,points=runs)


def main():
    bench.initialize()
    torch.manual_seed(6033)
    net=p.Moments().double()
    # NumPy 2 removed the np.math alias used by the two original IDE utilities.
    with patch.object(np,'math',math,create=True):
        out=dict(torch=torch.__version__,numpy=np.__version__,threads=torch.get_num_threads(),
                 map_parameters=sum(x.numel() for x in net.map.parameters()),
                 gauge=symmetry(net),physical_rotation=physical(net),cost=perf())
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
