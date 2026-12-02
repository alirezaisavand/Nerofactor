"""CPU checks at the Gate 20 dispatch and numeric evidence boundaries."""
import ast
from collections import Counter
from pathlib import Path
import os
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import bell_joint_gate20 as m
from experiments import analyze_bell_joint_gate20 as analysis
from experiments import bell_joint_gate20 as run
from experiments import bell_joint_held_gate20 as held
from infrastructure.signatures import SignatureError


@pytest.fixture(scope='module')
def plan():
    path=m.ROOT/m.FREEZE
    return m.freeze(path,m.digest(path))


def test_frozen_controls_and_held_work(plan,tmp_path):
    original=m.gate19.original()
    for key in ('lights','policy','support','construction_shader','initialization','steps'):
        assert plan[key]==original[key]
    assert plan['arms'][m.AMBIENT]['representation']==original['arms'][m.KNOWN]['representation']
    assert plan['arms'][m.AMBIENT]['work']==original['arms'][m.KNOWN]['work']
    assert plan['arms'][m.D2]['representation'] is None
    assert plan['arms'][m.D2]['work']['shader_calls']==60960
    assert plan['held_work']==m.work(19516,128)
    assert plan['held_work']['BRDF_point_directions']*3==plan['held_work']['component_point_directions']
    foreign=tmp_path/'freeze.json'
    m.write(foreign,plan)
    with pytest.raises(SignatureError,match='Foreign'):
        m.freeze(foreign,m.digest(foreign))


@pytest.mark.parametrize('arm',m.ARMS)
def test_actual_generated_dispatch(arm,plan,tmp_path,monkeypatch):
    code=run.trainer_source(arm)
    ast.parse(code,feature_version=(3,8))
    assert "tensor(pool['linear_rgb'][selected])" in code
    assert "probe_diffuse_white=True" in code
    assert "acquisition.compatibility_light(shader)" in code
    p=m.paths(plan)
    sha=m.digest(m.ROOT/m.FREEZE)
    auth=tmp_path/'cpu-fixture-authorization.json'
    commit='0'*40
    m.write(auth,m.authorization(plan,commit,sha))
    args=SimpleNamespace(phase=arm,freeze=m.ROOT/m.FREEZE,freeze_sha256=sha,commit=commit,
                         authorization=auth,authorization_sha256=m.digest(auth))
    monkeypatch.setattr(run,'validate_runtime',lambda paths:None)
    monkeypatch.setattr(os,'statvfs',lambda path:SimpleNamespace(f_flag=os.ST_RDONLY))

    class ReachedAcquisition(Exception):
        pass

    def stop(acquisition,f,path):
        assert path==p['oracle']
        assert acquisition.freeze(args.freeze,sha)==plan
        assert f['arm_training']['illumination']=='learned_directional_v1'
        assert ('tensor_training' in f)==(arm==m.AMBIENT)
        assert not args.output.exists()
        raise ReachedAcquisition

    monkeypatch.setattr(run.Acquisition,'geometry',stop)
    with pytest.raises(ReachedAcquisition):
        run.execute_training(plan,args,p)


def test_fitting_pool_and_analytic_dispatch_isolation(plan,tmp_path,monkeypatch):
    paths=m.paths(plan)
    mockL0=tmp_path/'L0'
    mockL0.mkdir()
    (mockL0/'sampling-tapes.jsonl').touch()
    paths['L0']=mockL0
    acquisition=run.Acquisition(plan,paths,SimpleNamespace(phase=m.D2,output=tmp_path/'output'))
    acquisition.args.output.mkdir()
    x=np.empty((3,3))
    components=np.arange(27).reshape(3,3,3)
    monkeypatch.setattr(m.g13,'fit_pool',lambda _:dict(position=x,normals=x,outgoing=x,linear_components=components))
    pool=acquisition.fit_pool({})
    assert set(pool)=={'position','normals','outgoing','linear_rgb'}
    np.testing.assert_array_equal(pool['linear_rgb'],components[:,2])
    assert not np.shares_memory(pool['linear_rgb'],components)
    acquisition.sampling.stream.close()
    acquisition.sampling.reference.close()

    shader=SimpleNamespace(cfg=dict(m.g16.SHADER),_environment=None)
    with acquisition.compatibility_light(shader):
        assert shader.cfg['known_environment']==m.g15.LIGHTS['L1']
        with pytest.raises(SignatureError,match='leaked'):
            acquisition.check_learned_dispatch(shader)
    assert shader.cfg==m.g16.SHADER
    shader._environment=(lambda p,d:None,run.LEARNED_CALLBACK)
    acquisition.check_learned_dispatch(shader)
    with pytest.raises(SignatureError,match='construction'):
        with acquisition.compatibility_light(shader):
            pass


def test_native_directional_weights_restore_without_pickle(monkeypatch,tmp_path):
    torch=pytest.importorskip('torch')
    # Use the actual pinned predictor, direction dispatch and IDE mathematics
    # on CPU, without importing the native renderer or creating its model.
    monkeypatch.setattr(torch.Tensor,'cuda',lambda self:self)
    source=ast.parse((m.ROOT/'scientific_sources/material_a/network/field.py').read_text())
    methods=next(node for node in source.body if isinstance(node,ast.ClassDef) and node.name=='MCShadingNetwork')
    predict=next(node for node in methods.body if isinstance(node,ast.FunctionDef) and node.name=='predict_outer_lights')
    funcs=[node for node in source.body if getattr(node,'name',None) in ('ExpActivation','make_predictor')]
    space=dict(torch=torch,nn=torch.nn)
    exec(compile(ast.Module(body=[*funcs,predict],type_ignores=[]),'native-light-fixture','exec'),space)
    ide_source=m.ROOT/'scientific_sources/material_a/utils/ref_utils.py'
    exec(compile(ide_source.read_bytes(),str(ide_source),'exec'),space)
    fixture=SimpleNamespace(make_predictor=space['make_predictor'],generate_ide_fn=space['generate_ide_fn'],
                            MCShadingNetwork=SimpleNamespace(predict_outer_lights=space['predict_outer_lights']))
    model=fixture.make_predictor(72,3,activation='exp',exp_max=20)
    state={k:v.detach().numpy() for k,v in model.state_dict().items()}
    path=tmp_path/'step-10000/outer-light-state.npz'
    path.parent.mkdir()
    np.savez_compressed(path,**state)
    receipt=dict(outputs={'step-10000/outer-light-state.npz':m.item(path)},
                 learned_light_witnesses=[dict(outer_sha256=held.numeric_state_hash(state))])
    restored=held.directional_model(held.endpoint_light(tmp_path,receipt),fixture,torch,'cpu')
    points=torch.tensor([[0.,0.,1.],[.6,0.,.8],[-.8,.6,0.]],dtype=torch.float64)
    encoder=fixture.generate_ide_fn(5)
    with torch.no_grad():
        expected=model(encoder(points.float(),0))
        torch.testing.assert_close(restored(points),expected,rtol=0,atol=0,equal_nan=True)
        assert torch.isfinite(expected[1:]).all()
    receipt['learned_light_witnesses'][0]['outer_sha256']='0'*64
    with pytest.raises(SignatureError,match='foreign'):
        held.endpoint_light(tmp_path,receipt)


def test_shared_integrator_calls_actual_roles(monkeypatch):
    torch=pytest.importorskip('torch')
    from experiments import bell_highlight_pilot_e11d as kernel
    from experiments import bell_quadrature_e11e as quadrature
    monkeypatch.setattr(torch.Tensor,'cuda',lambda self:self)
    monkeypatch.setattr(quadrature,'midpoint_grid',lambda grid:(np.array([[0.,0.,1.],[.6,0.,.8]]),1.))
    monkeypatch.setattr(quadrature,'query_visibility',
        lambda t,tracer,p,wi:(torch.tensor([[True,False]]),None))
    evaluations=[]
    def brdf(t,wi,wo,params):
        evaluations.append(params['color'][0,0].item())
        return torch.ones_like(wi)*params['color'][0,0],torch.zeros_like(wi)
    monkeypatch.setattr(kernel,'kernel_axes',brdf)
    class CPU:
        def zeros(self,*args,**kwargs):
            kwargs.pop('device',None)
            return torch.zeros(*args,**kwargs)
        def __getattr__(self,name):
            return getattr(torch,name)
    calls=Counter()
    def charge(key,n):
        calls[key]+=n
    z=np.array([[0.,0.,1.]])
    materials={a:dict(axis=z,widths_major_minor=np.array([[.35,.08]]),
                     color=np.full((1,3),i+1.,np.float64),metallic=np.zeros((1,1))) for i,a in enumerate(m.ARMS)}
    lights={a:dict(ambient=[v]*3,lobes=[]) for a,v in [('L1',3.),('third',5.)]}
    learned={a:lambda d,v=v:torch.full_like(d,v) for a,v in zip(m.ARMS,(7.,11.))}
    render=held.integrator(lights,learned)
    result=render(dict(position=z,normals=z,outgoing=z,pixel_indices=np.array([3])),materials,
                  np.array([0]),2,None,CPU(),charge)
    assert evaluations==[1.,2.]
    assert calls==dict(shadow_directions=2,BRDF_point_directions=4,environment_point_directions=4,
                       learned_environment_point_directions=2,component_point_directions=12)
    np.testing.assert_array_equal(result['components'][:,0,2,0],[7.,3.,5.,22.,6.,10.])


def test_reuse_reference_captures_and_counts(plan):
    p=m.paths(plan)
    refs,_,_=m.archives(plan,p)
    def fetch(c,view,ids,n,kind):
        assert kind=='base'
        assert np.array_equal(ids['pixels'],view['pixel_indices'])
        base=held.reference.reference_view(refs,view,c)
        j=list(m.g15.BASE).index(n)
        values=np.repeat(base['components'][j,:,0:1],len(m.ROLES),axis=1)
        return dict(pixels=ids['pixels'],grid=np.array(n),components=values,visibility=base['visibility'][j])
    views,work=held.solve(plan,p,refs,fetch)
    assert set(views)=={str(c) for c in m.HELD}
    assert all(not row['refined_pixels'] for _,row in views.values())
    assert work['shadow_directions']==19516*(256**2+512**2)
    assert 0<work['learned_environment_point_directions']<2*work['shadow_directions']


def test_weighted_gain_is_a_metric_and_preserves_raw_map():
    theta=(np.arange(128)[:,None]+.5)*np.pi/128
    phi=(np.arange(256)[None,:]+.5)*2*np.pi/256
    dirs=np.stack([np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),
                   np.broadcast_to(np.cos(theta),(128,256))],-1)
    truth=analysis.reference_map(dirs,m.g15.LIGHTS['L1'])
    raw=(2*truth).astype(np.float32)
    saved=raw.copy()
    row=analysis.light_metrics(dict(directions=dirs,linear_RGB=raw,known_linear_RGB=truth))
    assert row['relative_L2']==pytest.approx(1)
    assert row['evaluation_only_global_gain']==pytest.approx(.5)
    assert row['gain_aligned_relative_L2']<1e-7
    np.testing.assert_array_equal(raw,saved)


def test_held_contrasts_keep_gain_out_of_render_scores(tmp_path):
    shape=(2,2,3,3)
    values={name:np.ones(shape)*scale for name,scale in
            [('true/L1',1.),('true/third',2.),(f'{m.KNOWN}/L1',1.1),(f'{m.KNOWN}/third',2.1)]}
    for arm in m.ARMS:
        for light,scale in [('estimated',.9),('L1',1.2),('third',2.3)]:
            values[f'{arm}/{light}']=np.ones(shape)*scale
    cohort={'all':np.ones(2,bool)}
    result=analysis.render_scores(values,cohort,dict(known=4,raster=5))
    row=result[f'{m.AMBIENT}/estimated_vs_L1_truth']
    assert row['cohorts']['all']['RGB']['rmse']==pytest.approx(.1)
    assert row['known_raster_RMSE']['RGB']==pytest.approx(.1/np.sqrt(2))
    assert row['full_raster_defined'] is False
    residual=analysis.light_interaction(values,m.AMBIENT)
    assert residual['lower_local_error_under_estimated']==2
    assert residual['joint_mse']==pytest.approx(residual['material_mse']+
            residual['light_change_mse']+residual['cross_term'])
