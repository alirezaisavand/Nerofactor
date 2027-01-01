import ast
import linecache
from pathlib import Path
import subprocess
import textwrap
from unittest.mock import Mock, patch

import numpy as np
import pytest

from experiments import run_smoothcylinder_intrinsic as p
from experiments import smoothcylinder_intrinsic_train as t


def test_empty_anchor_batch_has_no_tangent_or_sdf_work():
    torch=pytest.importorskip('torch')
    weights=torch.full((t.BATCH_RAYS,2),.4,dtype=torch.float32)
    points=weights.new_zeros((t.BATCH_RAYS,2,3))
    native_inner=torch.ones_like(weights,dtype=torch.bool)
    gradient=weights.new_tensor([[0.,0.,1.]]).expand(native_inner.numel(),3)
    sdf=weights.new_zeros(native_inner.numel())
    cases=(
        (native_inner,weights,sdf+t.ANCHOR_SDF*2,gradient),
        (native_inner,weights,sdf,torch.zeros_like(gradient)),
        (native_inner,torch.zeros_like(weights),sdf,gradient),
        (torch.zeros_like(native_inner),weights,sdf[:0],gradient[:0]),
    )
    sdf_fn=Mock(side_effect=AssertionError('Unexpected SDF query'))
    with patch.object(t,'tangent_pairs',side_effect=AssertionError('Unexpected tangent construction')) as tangent:
        for inner,w,values,grad in cases:
            loss,record=t.regularize(torch,sdf_fn,points,inner,w,values,grad,t.START+9)
            assert loss.ndim==0 and loss.dtype==w.dtype and loss.device==w.device
            assert loss.item()==0 and not loss.requires_grad
            assert record==dict(anchors=0,points=0,pairs=0,outlier_pairs=0,mean_chord2=0.)
    tangent.assert_not_called()
    sdf_fn.assert_not_called()


def test_planar_loss_and_no_render_weight_gradient():
    torch=pytest.importorskip('torch')
    k=torch.tensor(0.,dtype=torch.float64,requires_grad=True)
    x=torch.tensor([.25,0.,0.],dtype=k.dtype).repeat(8,2,1)
    x.requires_grad_()
    w=torch.full((8,2),.4,dtype=k.dtype,requires_grad=True)
    inner=torch.ones_like(w,dtype=torch.bool)
    sdf=lambda points:points[:,2]+k*points[:,0].square()
    loss,row=t.regularize(torch,sdf,x,inner,w,sdf(x[inner]),x.new_tensor([[0.,0.,1.]]).expand(16,3),1000)
    g,dw,dx=torch.autograd.grad(loss,(k,w,x),allow_unused=True)
    assert row['points']==4 and row['witness']['pairs']==2 and loss.item()==0
    assert g.item()==0 and dw is None and dx is None


def test_sphere_tangent_geometry_and_edge_attenuation():
    torch=pytest.importorskip('torch')
    x=torch.tensor([[0.,0.,.3]],dtype=torch.float64)
    normal=x/.3
    q=t.tangent_pairs(torch,x,normal,torch.zeros(1,dtype=x.dtype))
    q=torch.reshape(q,(4,3))
    np.testing.assert_allclose(torch.linalg.norm(q-x,dim=-1).numpy(),t.H,rtol=1e-12)
    normal_q=torch.nn.functional.normalize(q,dim=-1)
    loss,valid,chord=t.pair_loss(torch,normal_q,torch.linalg.norm(q,dim=-1)-.3,q)
    assert valid.all()
    close=4*t.H**2/(.3**2+t.H**2)
    np.testing.assert_allclose(chord.numpy(),close,rtol=1e-12)
    assert float(loss)==pytest.approx(close/(close+t.SCALE**2))
    angle=torch.tensor([.05,np.pi/2],dtype=torch.float64,requires_grad=True)
    v=torch.stack((angle.sin(),torch.zeros_like(angle),angle.cos()),-1)
    first=x.new_tensor([[0.,0.,1.]]).expand(2,3)
    grad=torch.stack((first,v),dim=1).reshape(4,3)
    loss,ok,_=t.pair_loss(torch,grad,q.new_zeros(4),q)
    small,large=torch.autograd.grad(loss,angle)[0]
    assert ok.all() and 1000*large<small


def test_curvature_parameter_gradient_finite_difference():
    torch=pytest.importorskip('torch')
    x=torch.zeros((8,2,3),dtype=torch.float64)
    w=torch.full((8,2),.4,dtype=x.dtype)
    mask=torch.ones_like(w,dtype=torch.bool)
    base=x.new_tensor([[0.,0.,1.]]).expand(16,3)
    def compute(k):
        sdf=lambda q:q[:,2]+.5*k*q[:,0].square()
        return t.regularize(torch,sdf,x,mask,w,x.new_zeros(16),base,1000)[0]
    k=torch.tensor(.9,dtype=x.dtype,requires_grad=True)
    analytic=torch.autograd.grad(compute(k),k)[0].item()
    h=1e-5
    numerical=((compute(k.detach()+h)-compute(k.detach()-h))/(2*h)).item()
    assert analytic>0 and np.isfinite(analytic) and abs(analytic-numerical)<1e-9
    assert t.weight(999)==0 and t.weight(1000)==.001 and 0<t.weight(19999)<.001 and t.weight(20000)==0


def test_actual_pinned_renderer_and_dispatch_compile():
    dispatcher=p.native_entry()
    assert dispatcher.__globals__['train'] is t.train
    assert t.generated().__globals__['install'] is t.install
    freeze=p.g.read(p.ROOT/p.previous.transfer.FREEZE)
    renderer=Path(freeze['official_root'])/'network/renderer.py'
    if not renderer.exists():
        pytest.skip('Pinned upstream source unavailable')
    source=renderer.read_text()
    cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='NeROShapeRenderer')
    f=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='render_core')
    source=textwrap.dedent(''.join(source.splitlines(keepends=True)[f.lineno-1:f.end_lineno]))
    filename='<intrinsic-native-render-fixture>'
    linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
    ns={}
    exec(compile(source,filename,'exec'),ns)
    assert 'intrinsic_normal' in t.render_binding(ns['render_core'],None,None).__code__.co_consts
    launcher=p.launcher()
    subprocess.run(['bash','-n'],input=launcher,text=True,check=True)
    assert 'launch T-A train' in launcher and 'launch N-A train' not in launcher
    assert 'dst=/inputs/orientation' not in launcher and 'predict' not in launcher
