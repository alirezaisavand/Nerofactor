"""Data, optimizer AST, initialization and finalization tests without native models."""
import ast
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pytest
from benchmarks import bell_practical_joint_gate23 as m
from experiments import train_bell_practical_joint_gate23 as training
from experiments import render_bell_practical_joint_gate23 as rendering


@pytest.fixture
def definition():
    return m.read(m.ROOT/m.FREEZE)


def optimizer_loop(code):
    tree=ast.parse(code)
    return next(x for x in ast.walk(tree) if isinstance(x,ast.For) and isinstance(x.target,ast.Name)
                and x.target.id=='step' and ast.unparse(x.iter)=='range(10000)')


def test_exact_accepted_optimizer_loop():
    current=training.trainer_source();prior=training.parent.trainer_source(m.ARM)
    assert ast.dump(optimizer_loop(current))==ast.dump(optimizer_loop(prior))
    train=next(x for x in ast.parse(current).body if isinstance(x,ast.FunctionDef) and x.name=='train')
    calls=[ast.unparse(x.func) for x in ast.walk(train) if isinstance(x,ast.Call)]
    assert 'hetero.point_errors' not in calls
    assert 'acquisition.illumination_reference' not in calls
    assert 'acquisition.compatibility_light' not in calls
    assert calls.count('torch.load')==1
    assert 'acquisition.compatibility_admitted' in calls
    assert 'hetero.freeze' in calls and 'hetero.dataset' in calls


def test_geometry_inventory_keeps_excess_and_invalid_correspondence(definition):
    f=definition;p=m.paths(f)
    fitting=extra=invalid=0
    for c in f['splits']['train']:
        v=m.view(f,p,int(c))
        with np.load(p['audit']/f'fitting/{c}.npz',allow_pickle=False) as z:
            ids=v['pixel_indices']
            np.testing.assert_array_equal(ids,np.flatnonzero(z['hit']))
            extra+=int((~z['oracle_hit'][ids]).sum())
            invalid+=int((z['common'][ids]&~z['valid'][ids]).sum())
        fitting+=len(ids)
    assert (fitting,extra,invalid)==(491272,231,2191)


def test_reject_physical_keys_in_optimizer_file(definition,tmp_path):
    f=definition;p=m.paths(f);c=14
    source=p['data']/f'fitting/{c}.npz'
    values=m.numeric(source);values['Q_world']=np.zeros((len(values['pixel_indices']),3,3))
    (tmp_path/'fitting').mkdir();np.savez(tmp_path/f'fitting/{c}.npz',**values)
    f=dict(f,data_files=dict(f['data_files'],**{f'fitting/{c}.npz':m.item(tmp_path/f'fitting/{c}.npz')}))
    with pytest.raises(ValueError,match='schema'):m.view(f,dict(data=tmp_path),c)


def test_real_initialization_and_finalization_dispatch(definition,tmp_path):
    sha=m.digest(m.ROOT/m.FREEZE);f=m.frozen(m.ROOT/m.FREEZE,sha);p=m.paths(f)
    args=SimpleNamespace(phase=m.ARM,output=tmp_path/'arm',freeze=m.ROOT/m.FREEZE,freeze_sha256=sha,
                         arm_initial=p['data']/'initial/ambient.json')
    acquisition=training.Acquisition(f,p,args)
    tree=ast.parse(training.trainer_source())
    final=next(x for x in ast.walk(tree) if isinstance(x,ast.Expr) and isinstance(x.value,ast.Call)
               and ast.unparse(x.value.func)=='hetero.freeze')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[final],type_ignores=[])),'finalization','exec'),
         dict(hetero=acquisition,args=args))
    args.freeze=m.ROOT/m.original.FREEZE
    with pytest.raises(ValueError,match='Foreign'):exec(compile(ast.fix_missing_locations(
        ast.Module(body=[final],type_ignores=[])),'finalization','exec'),dict(hetero=acquisition,args=args))
    anchor_check=next(x for x in ast.walk(tree) if isinstance(x,ast.Expr) and isinstance(x.value,ast.Call)
        and ast.unparse(x.value.func)=='require' and len(x.value.args)>1
        and isinstance(x.value.args[1],ast.Constant) and x.value.args[1].value=='Fresh arm weights or buffers differ from its accepted historical initialization')
    block=compile(ast.fix_missing_locations(ast.Module(body=[anchor_check],type_ignores=[])),'initialization','exec')
    env=dict(require=m.require,json=json,args=args,initial=f['ambient_initial'])
    exec(block,env)
    with pytest.raises(ValueError):exec(block,dict(env,initial=dict(f['ambient_initial'],state_sha256='foreign')))


def test_learned_dispatch_guard(definition):
    cfg=dict(m.original.g16.SHADER,indirect_mode='zero_bounce_v1',outer_light_version='direction')
    shader=SimpleNamespace(cfg=cfg,_environment=(lambda *_:None,training.parent.LEARNED_CALLBACK))
    a=object.__new__(training.Acquisition)
    a.check_learned_dispatch(shader)
    shader._environment=None
    with pytest.raises(ValueError):a.check_learned_dispatch(shader)
    shader._environment=(lambda *_:None,'known-analytic')
    with pytest.raises(ValueError):a.check_learned_dispatch(shader)


def test_work_moves_32_calls_without_changing_budget(definition):
    f=definition;w=m.work(f['counts'])
    assert w==f['training_work']
    assert w['shader_calls']+f['compatibility_work']['shader_calls']==61538
    assert w['shadow_rays']+f['compatibility_work']['shadow_rays']==45855031296
    assert f['index_sha256']==m.index_hash(491272)


def test_reference_merge_preserves_archived_rows():
    def state(ids):
        x=np.full((2,len(ids),1,3,3),.125,np.float64);x[:,:,:,2]=.25
        return dict(pixels=np.asarray(ids),components=x,visibility=np.ones((2,len(ids)),np.int64),
                    grids=np.tile(np.array([256,512])[:,None],(1,len(ids))))
    old,patch=state([1,8]),state([3])
    merged=rendering.merge(old,patch,np.array([1,3,8]))
    np.testing.assert_array_equal(merged['components'][:,[0,2]],old['components'])
    with pytest.raises(ValueError):rendering.merge(old,patch,np.array([1,8]))


def test_fixed_tuple_and_truth_undefined_mask(definition):
    f=definition;p=m.paths(f);v=rendering.panel_view(f,p)
    material=rendering.fixed_material(v,f['compatibility_panel']['material'])
    np.testing.assert_allclose((material['axis']*v['normals']).sum(1),0,atol=2e-6)
    np.testing.assert_allclose(np.linalg.norm(material['axis'],axis=1),1,atol=2e-6)
    from experiments.analyze_bell_practical_joint_gate23 import truth
    all_view=m.view(f,p,58);receiving,valid,d=truth(f,p,58,all_view)
    assert len(valid)==4155 and int(valid.sum())==4139
    assert (receiving['Q'][~valid]==0).all()
    assert len(d['pixel_indices'])==4139
