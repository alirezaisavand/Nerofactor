"""Focused checks at the pinned renderer and factorial boundaries."""
import ast
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks import bell_geometry_gate25 as b
from experiments import bell_geometry_gate25 as lifecycle
from experiments.evaluate_bell_geometry_gate25 import capture_runner, checkpoint_without_surface, consistency_probe
from experiments.report_bell_geometry_gate25 import contrasts, score_rows, supports
from scientific_variants import geometry_mask_free_v1 as mask_free

FILE=b.ROOT/'scientific_sources/geometry_g/network/renderer.py'


def fixture():
    source=ast.parse(FILE.read_text())
    original=next(n for n in source.body if getattr(n,'name','')=='NeROShapeRenderer')
    names={'_construct_ray_batch','_shuffle_train_batch','train_step','test_step'}
    methods=[n for n in original.body if getattr(n,'name','') in names]
    build=next(n for n in source.body if getattr(n,'name','')=='build_imgs_info')
    scope=dict(np=np,torch=torch,F=F,BaseDatabase=object,color_map_forward=lambda a: a)
    exec(compile(ast.Module(body=[build]+methods,type_ignores=[]),str(FILE),'exec'),scope)
    cls=type('Shape',(),{k:scope[k] for k in names})
    return SimpleNamespace(NeROShapeRenderer=cls,build_imgs_info=scope['build_imgs_info'])


def test_archived_sampler_does_not_depend_on_label_values(monkeypatch):
    parent=fixture()
    build,child=mask_free.methods(parent)
    images=dict(imgs=torch.arange(36,dtype=torch.float32).reshape(1,3,3,4)/36,
                Ks=torch.eye(3)[None],poses=torch.eye(4)[None,:3])
    def rank(cls, info):
        r=cls()
        r.train_batch,_,r.tbn,_,_=r._construct_ray_batch(info)
        torch.manual_seed(6033)
        r._shuffle_train_batch()
        return {k:v for k,v in r.train_batch.items() if k!='masks'},torch.get_rng_state()
    a,arng=rank(parent.NeROShapeRenderer,dict(images,masks=torch.zeros(1,3,4)))
    c,crng=rank(parent.NeROShapeRenderer,dict(images,masks=torch.ones(1,3,4)))
    d,drng=rank(child,images)
    assert set(a)==set(c)==set(d)=={'dirs','rgbs','idxs'}
    assert all(torch.equal(a[k],c[k]) and torch.equal(a[k],d[k]) for k in a)
    assert torch.equal(arng,crng) and torch.equal(arng,drng)
    class RGB:
        def get_image(self, _):return np.zeros((3,4,3),np.uint8)
        def get_K(self, _):return np.eye(3)
        def get_pose(self, _):return np.eye(4)[:3]
        def get_mask(self, _):raise AssertionError('mask access')
    assert set(build(RGB(),['58']))=={'imgs','Ks','poses'}
    assert 'get_depth' not in child.test_step.__code__.co_names


def test_actual_training_step_ignores_mask_objective(monkeypatch):
    renderer=fixture()
    original=renderer.NeROShapeRenderer
    _,child=mask_free.methods(renderer)
    monkeypatch.setattr(torch.Tensor,'cuda',lambda self:self)
    def execute(cls,mask):
        x=cls(); weight=torch.tensor(.3,requires_grad=True)
        x.cfg=dict(train_ray_num=2,use_refscores=False);x.tbn=6;x.train_batch_i=0;x.is_nerf=False
        x.train_batch=dict(rgbs=torch.arange(18,dtype=torch.float32).reshape(6,3)/18)
        if mask is not None:x.train_batch['masks']=torch.full((6,),mask)
        x.train_poses=torch.eye(4)[None,:3]
        x._process_ray_batch=lambda *_:(None,)*5
        x.get_anneal_val=lambda _:0.
        x.render=lambda *a,**k:dict(ray_rgb=weight*torch.ones(2,3),fg_acc=weight*torch.ones(2),
                fg_rgb=weight*torch.ones(2,3),bg_rgb=weight*torch.ones(2,3),loss_opacity=weight.square())
        x.compute_rgb_loss=lambda a,c,w=None:((a-c)**2).mean()
        out=x.train_step(20)
        loss=out['loss_rgb']+out['loss_opacity']
        return out,torch.autograd.grad(loss,weight)[0]
    off,g0=execute(original,0.)
    on,g1=execute(original,1.)
    absent,g2=execute(child,None)
    assert off['loss_mask']!=on['loss_mask']
    assert set(absent)==set(off)-{'loss_mask','loss_fg','loss_bg'}
    assert all(torch.equal(absent[k],off[k]) and torch.equal(absent[k],on[k]) for k in absent)
    assert torch.equal(g0,g1) and torch.equal(g0,g2)
    for arm in (False,True):
        lifecycle.train_runner(arm)
        lifecycle.completed_runner(arm)


def test_factorial_interaction_and_undefined_support():
    row=contrasts(dict(zip(b.CELLS,[4,5,8,6])))
    assert row['tensor_main']==-.5 and row['mask_removal_main']==2.5 and row['interaction']==-3
    data={k:dict(valid=np.array([True,i!=3])) for i,k in enumerate(b.CELLS)}
    assert supports(data,'valid')['all_four'][1].tolist()==[True,False]
    assert len(supports(data,'valid'))==11
    assert contrasts({k:None for k in b.CELLS}) is None
    assert checkpoint_without_surface(np.empty((0,3)),np.empty((0,3),int),np.empty(0,bool),{})==(None,None)
    from experiments.analyze_bell_practical_joint_gate23 import residual_sums
    empty=residual_sums(np.empty((0,3)),np.empty((0,3)))
    geometry={k:[np.empty(0)] for k in ('normal_degrees','displacement')}
    assert score_rows(geometry,{'RGB':[empty]}, {})['rendering']['RGB']['RMSE'] is None
    capture_runner()


def test_tiny_surface_keeps_sdf_eligibility_threshold():
    class LinearSDF:
        points=gradient_points=0
        def __call__(self, points, gradients):
            self.points+=len(points)
            self.gradient_points+=len(points) if gradients else 0
            self.last_inside=np.ones(len(points),bool)
            return points[:,0],np.tile([1.,0.,0.],(len(points),1))
    report,_=consistency_probe()(np.zeros((1,3)),np.array([[1.,0.,0.]]),LinearSDF())
    assert report['eligible']==1 and report['interior_failures']==0 and not report['passed']
