"""Synthetic CPU witnesses for the changed G appearance and lifecycle boundary."""
import ast
import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from benchmarks.bell_geometry_gate24 import ROOT
from experiments.bell_geometry_gate24 import initial_witness, bound_train
from experiments.bell_geometry_gate10_train_v1 import state_sha
from infrastructure.signatures import SignatureError
from scientific_sources.geometry_g.utils import ref_utils
from scientific_variants import geometry_tensor_ide_v1 as method


def pack(a):
    return torch.stack([a[:,i,j] for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))],-1)


def direction(a):
    return F.normalize(torch.tensor([a],dtype=torch.double),dim=-1)


def reflect(v,n):
    return 2*(v*n).sum(-1,keepdim=True)*n-v


def test_axis_exchange_sign_rotation_and_reflection_differential():
    n=direction([1,4,-2]);v=direction([2,1,3]);r=reflect(v,n)
    a=F.normalize(torch.cross(n,v,dim=-1),dim=-1);h=torch.cross(n,a,dim=-1)
    def tensor(u,w,mu,nu):
        return mu*method.outer(u,u)+nu*method.outer(w,w)
    s=tensor(a,h,.7,-.4)
    dev=method.tangent_deviator(pack(s),n)
    m=method.reflected_moment(dev,n,r)
    for other in (tensor(-a,h,.7,-.4),tensor(h,a,-.4,.7)):
        torch.testing.assert_close(method.tangent_deviator(pack(other),n),dev)
    rot=torch.linalg.qr(torch.tensor([[1.,2.,4.],[2.,-3.,5.],[3.,1.,2.]],dtype=n.dtype))[0]
    rotated=method.tangent_deviator(pack(rot@s@rot.T),n@rot.T)
    torch.testing.assert_close(method.reflected_moment(rotated,n@rot.T,r@rot.T),rot@m@rot.T)
    j=torch.autograd.functional.jacobian(lambda x:reflect(v,F.normalize(x,dim=-1)),n).reshape(3,3)/2
    transported=j@dev@j.T
    torch.testing.assert_close(m,transported-transported.diagonal(dim1=-2,dim2=-1).sum()*method.outer(r,r))
    assert abs(m[0].trace().item())<1e-12
    turned=method.reflected_moment(method.tangent_deviator(pack(tensor(h,a,.7,-.4)),n),n,r)
    assert (method.quadrupole(turned)[0]-method.quadrupole(m)[0]).abs().max()>.02


def test_isotropy_bounds_and_sdf_gradient():
    # Implicit quadratic surface with an analytic SDF-gradient path through the normal.
    p=torch.tensor([[.31,.5,-.48]],dtype=torch.double,requires_grad=True)
    s=torch.tensor([[.21,-.42,.14,.36,.11,-.07]],dtype=p.dtype,requires_grad=True)
    v=direction([1,-1,2])
    def signal(p,s):
        potential=(p.square()*p.new_tensor([1,1.3,.7])).sum()
        n=F.normalize(torch.autograd.grad(potential,p,create_graph=True)[0],dim=-1)
        r=reflect(v,n)
        return torch.cat(method.quadrupole(method.reflected_moment(method.tangent_deviator(s,n),n,r)),-1)
    assert torch.autograd.gradcheck(signal,(p,s),eps=1e-6,atol=1e-7)
    assert torch.autograd.grad(signal(p,s).sum(),p)[0].norm()>.01
    iso=torch.zeros_like(s,requires_grad=True)
    assert torch.equal(signal(p,iso),torch.zeros(1,6,dtype=p.dtype))
    assert torch.autograd.grad(signal(p,iso).sum(),iso)[0].norm()>.01
    for size in (1e-8,1.,1e25):
        n=torch.tensor([[0.,0.,1.]]);r=torch.tensor([[1.,0.,0.]])
        raw=(s.detach().float()*size).requires_grad_()
        e=method.tangent_deviator(raw,n)
        assert e.norm()<=1.000001 and torch.isfinite(e).all()
        value=torch.cat(method.quadrupole(method.reflected_moment(e,n,r)),-1).sum()
        assert torch.isfinite(torch.autograd.grad(value,raw)[0]).all()


def fixture_parent():
    # Actual pinned forward/specular/diffuse functions. Only dependencies for heads,
    # LUT texture and display transfer are stand-ins; no native model or GPU.
    path=ROOT/'scientific_sources/geometry_g/network/field.py'
    tree=ast.parse(path.read_text());node=next(e for e in tree.body if getattr(e,'name','')=='AppShadingNetwork')
    env=dict(torch=torch,np=np,nn=nn,F=F,linear_to_srgb=lambda x:x,
             dr=SimpleNamespace(texture=lambda lut,uv,**kw:torch.ones_like(uv)*.25))
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),env)
    class Tiny(env['AppShadingNetwork']):
        def __init__(self,cfg):
            nn.Module.__init__(self)
            self.cfg={'sphere_direction':False,'human_light':False}
            with patch.object(torch.Tensor,'cuda',lambda t:t):
                self.sph_enc=ref_utils.generate_ide_fn(5)
            for key,d in (('albedo_predictor',3),('metallic_predictor',1),('roughness_predictor_x',1),('roughness_predictor_y',1)):
                setattr(self,key,nn.Sequential(nn.Linear(259,d),nn.Sigmoid()))
            self.outer_light=nn.Linear(144,3)
            self.inner_light=nn.Linear(147,3)
            self.inner_weight=nn.Linear(6,1)
            self.pos_enc=self.dir_enc=lambda x:x
            self.FG_LUT=torch.zeros(1,1,1,2)
    return Tiny


def dispatch_witness():
    base=fixture_parent()
    torch.manual_seed(6033);original=base({});expected_rng=torch.get_rng_state()
    torch.manual_seed(6033);new=method.appearance_class(base)({})
    assert torch.equal(torch.get_rng_state(),expected_rng)
    for k,val in original.state_dict().items(): assert torch.equal(val,new.state_dict()[k])
    features=torch.linspace(-.5,.5,256).reshape(1,256)
    n=direction([2,3,5]).float().requires_grad_();v=direction([1,-2,4]).float()
    xyz=torch.tensor([[.2,.1,-.3]])
    calls=(xyz,n,v,features,None,True)
    old=original(*calls);fresh=new(*calls)
    for a,b in zip(old,fresh):
        if isinstance(a,dict):
            for k in a:assert torch.equal(a[k],b[k])
        else:assert torch.equal(a,b)
    # Use pre-display specular-light values to keep this witness independent of clipping.
    def raw(module):
        nnorm=F.normalize(n,dim=-1);r=reflect(v,nnorm)
        args=(xyz,features,r,n.new_tensor([[.25]]),n.new_tensor([[.4]]),None,0)
        return module.predict_specular_lights(*args,normals=nnorm)[0]
    y=raw(new)
    g=torch.autograd.grad(y.sum(),new.moment_weight)[0]
    assert g.norm()>.001
    with torch.no_grad():new.moment_bias.copy_(torch.tensor([.6,-.6,0.,0.,0.,0.]))
    y1=raw(new)
    with torch.no_grad():new.moment_bias.copy_(torch.tensor([-.6,.6,0.,0.,0.,0.]))
    y2=raw(new)
    d=(y1-y2).abs().max().item()
    normal_grad=torch.autograd.grad(y2.sum(),n)[0].norm().item()
    assert d>1e-5 and math.isfinite(normal_grad) and normal_grad>.001
    return dict(fixed_seed=6033,initial_output_max_absolute=0.,RNG_equal=True,
                initial_head_gradient_norm=g.norm().item(),quarter_turn_light_max_absolute=d,
                normal_gradient_norm=normal_grad,added_parameters=new.moment_bias.numel()+new.moment_weight.numel())


def test_native_dispatch_and_initial_rng():
    dispatch_witness()


def test_degree_two_basis_matches_original_ide():
    with patch.object(torch.Tensor,'cuda',lambda t:t):
        ide=ref_utils.generate_ide_fn(5)
    a=direction([2,-3,4]).float();b=direction([-1,2,2]).float()
    diff=ide(a,torch.zeros(1,1))-ide(b,torch.zeros(1,1))
    re,im=method.quadrupole(method.outer(a,a)-method.outer(b,b))
    torch.testing.assert_close(re,diff[:,2:5]);torch.testing.assert_close(im,diff[:,38:41])
    base=torch.randn(1,72)
    for bw in (0.,.2,1.):
        d=method.corrected_block(base,torch.tensor([[bw]]),(re,im))-base
        torch.testing.assert_close(d[:,2:5],bw*math.exp(-3*bw)*re)
        assert torch.equal(d[:,5:38],torch.zeros_like(d[:,5:38]))


def test_native_trainer_initial_admission():
    parent=fixture_parent();net=nn.Module()
    torch.manual_seed(6033);net.color_network=parent({});old=state_sha(net.state_dict())
    torch.manual_seed(6033);net.color_network=method.appearance_class(parent)({})
    optimizer=SimpleNamespace(param_groups=[dict(params=list(net.parameters()))])
    w=initial_witness(net,optimizer,old)
    assert w['initial_state_sha256']==old and w['full_initial_state_sha256']==state_sha(net.state_dict())
    assert w['added_parameters']==1542 and bound_train().__globals__['initial_witness'] is initial_witness
    with pytest.raises(SignatureError):initial_witness(net,optimizer,'0'*64)
    with torch.no_grad():net.color_network.moment_bias[0]=1
    with pytest.raises(SignatureError):initial_witness(net,optimizer,old)


def test_isotropic_shift_and_native_shape_loss_floor():
    n=direction([.4,.5,.9])
    eye=torch.eye(3,dtype=n.dtype)[None]
    assert method.tangent_deviator(pack(3*eye),n).abs().max()<1e-14
    # Actual training formula, including the scheduled outer RGB coefficient.
    p=ROOT/'scientific_sources/geometry_g/network/renderer.py'
    tree=ast.parse(p.read_text())
    cls=next(t for t in tree.body if getattr(t,'name',None)=='NeROShapeRenderer')
    methods=[t for t in cls.body if getattr(t,'name',None) in ('compute_rgb_loss','ref_score_wrapper')]
    ns=dict(torch=torch);exec(compile(ast.Module(body=methods,type_ignores=[]),str(p),'exec'),ns)
    fixture=type('ShapeLoss',(),dict(cfg={'rgb_loss':'charbonier'},ref_score_wrapper=ns['ref_score_wrapper']))()
    zero=torch.zeros(3,3,dtype=torch.double)
    torch.testing.assert_close(ns['compute_rgb_loss'](fixture,zero,zero),zero[:,0]+math.sqrt(.001))
