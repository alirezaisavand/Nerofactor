import ast
from collections import Counter
from copy import deepcopy
from pathlib import Path
from subprocess import check_output
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.bell_nero_gate29 import read
from experiments import analyze_bear_full_endpoint_gate34 as score
from experiments import bear_full_endpoint_gate34 as gate
from experiments import bear_full_endpoint_gate34_train as train
from experiments import bear_gate31_native as native
from experiments import bell_illumination_reference_gate15 as runtime
from infrastructure.signatures import SignatureError


def frozen():
    return gate.plan(gate.digest(gate.ROOT/gate.FREEZE))


@pytest.mark.parametrize('arm', train.ARMS)
def test_real_saved_prefix_regression_and_divergence(arm):
    f=frozen()
    root=gate.prefix_inputs(f,arm)
    expected=read(root/'receipt.json')
    fresh=deepcopy(expected)
    for key in ('effective_trainer','effective_renderer'):
        fresh[key]['total_step']=300000
    for row in fresh['probes']:
        for key in ('paired_v2_comparison','paired_v2_terms','paired_v2_stability'):
            row.pop(key,None)
        row['diagnostic_wall_seconds']=999.
    assert max(train.compare_prefix(fresh,expected,root,root).values())==0
    fresh['probes'][-2]['terms']['inner']['weighted_gradient_norm']+=.25
    with pytest.raises(SignatureError,match='Prefix numerical mismatch'):
        train.compare_prefix(fresh,expected,root,root)


def test_generated_native_observer_lifetime():
    code=ast.parse(train.geometry_train())
    observe=next(n for n in ast.walk(code) if isinstance(n,ast.FunctionDef) and n.name=='observe')
    # Execute the compiled observer with CPU stand-ins and the real gate hooks.
    ns=dict(require=lambda passed,msg: pytest.fail(msg) if not passed else None)
    exec(compile(ast.Module(body=[observe],type_ignores=[]),'native-gate34-test','exec'),ns)
    hits=[]
    p=SimpleNamespace(before=lambda t,v:hits.append(('before',v['step'])),
                      check_total=lambda t,s:hits.append(('check',s)),
                      after=lambda t,k:hits.append(('after',k)))
    t,frame_code=object(),object()
    report={'adam_returns':0,'step_1000_gate':{'passed':True}}
    ns.update(code=frame_code,t=t,owned={},sites={1:'before_backward',2:'before_optimizer',
              3:'after_optimizer',4:'iteration'},monitor=p,probes=set(),report=report,
              g=SimpleNamespace(STEP=300000,CADENCE=1000),budget=lambda **_:None,
              admit=lambda t:hits.append(('admit',report['adam_returns'])))
    for step in (998,999,1000,1001,299999):
        report['adam_returns']=step
        for site in (4,1,2,3):
            frames=SimpleNamespace(f_code=frame_code,f_lineno=site,
                f_locals=dict(self=t,step=step,start_step=0,loss=1.))
            ns['torch']=SimpleNamespace(is_tensor=lambda _:True,isfinite=lambda _:SimpleNamespace(item=lambda:True))
            ns['observe'](frames,'line',None)
    assert hits==[('before',998),('check',998),('after',999),
                  ('before',999),('check',999),('after',1000),('admit',1000)]
    compile(train.native_binding(),'native-gate34-binding','exec')


def test_real_native_dispatch_checks_exact_phase_and_arm(monkeypatch):
    f=frozen()
    called=[]
    monkeypatch.setattr(gate,'approval',lambda _,a,p:called.append(('approval',p)))
    monkeypatch.setattr(runtime,'validate_runtime',lambda p:called.append(('read_only',p)))
    def runner(plan,args,authorize):
        authorize(plan,args,Path('/authorization.json'))
        assert args.phase=='geometry_train' and plan['study_arm']=='continuous'
        assert native.geometry_train is train.geometry_train and native.run_geometry is train.run_geometry
        called.append(('train',plan['prefix_reference']['identity']))
    monkeypatch.setattr(gate.parent,'native',runner)
    gate.native(f,SimpleNamespace(phase='continuous-train'))
    assert called[1]==('read_only',(Path('/inputs/training'),Path('/inputs/jit'),Path('/inputs/prefix')))
    assert called[-1]==('train',f['prefix']['continuous']['identity'])


def test_exact_work_stage_context_and_archived_endpoint(tmp_path):
    f=frozen()
    root=gate.context_inputs(f)
    assert f['resources']['batch_seconds']==297000
    assert len(f['context']['captures'])==11 and (root/'geometry-camera-49.npz').exists() is False
    stage_root=tmp_path.resolve()
    gate.stage(f,stage_root)
    for arm in train.ARMS:
        assert {p.name for p in (stage_root/f'{arm}-prefix-input').iterdir()}==set(gate.PREFIX_FILES)
    narrowed=stage_root/'runtime-source'
    assert not list(narrowed.rglob('*.pth')) and not list(narrowed.rglob('geometry-camera-*.npz'))
    stage_cmd="""import sys;sys.path.insert(0,sys.argv[1]);from experiments import bear_full_endpoint_gate34 as g
from experiments import bear_gate31_native
assert g.plan(sys.argv[2])['phase_order']==list(g.PHASES)
assert 'torch' not in sys.modules
print('staged')"""
    assert check_output(['python3','-I','-B','-c',stage_cmd,str(narrowed),gate.digest(gate.ROOT/gate.FREEZE)],
                        text=True).strip()=='staged'
    auth=gate.authorization(f,'source',gate.digest(gate.ROOT/gate.FREEZE))
    assert list(auth['owned_cpu_checkpoint_reads'].values())==[[1000],[300000],[1000],[300000]]
    assert auth['retries']==auth['historical_checkpoint_reads']==auth['material_updates']==0
    old=read(gate.ROOT/f['context']['training']['path'])['commit']
    p='experiments/bear_gate31_native.py'
    def endpoint(text):
        return ast.dump(next(n for n in ast.parse(text).body if getattr(n,'name',None)=='geometry_endpoint'))
    assert endpoint((gate.ROOT/p).read_text())==endpoint(check_output(['git','show',old+':'+p],text=True))


def test_regional_score_holes_signed_orientation_and_floor_detail(tmp_path,monkeypatch):
    f=frozen()
    x,y=[len(f['regional'][k]) for k in ('x_mm','y_mm')]
    count=x*y
    rr,cc=np.indices((y,x))
    floor=rr<50
    wall=(rr>=50)&(rr<90)
    rim=(rr>=90)&(rr<110)
    height=np.where(floor,.003*np.cos(cc/2),np.where(rim,.06,.026)).ravel()
    d=1.25-height
    nz=np.tile([0.,0.,1.],(count,1))
    nz[wall.ravel()]=[.8,0.,.6]
    miss=(floor&(cc%4==0)).ravel()
    called=Counter()
    def capture(name,rays):
        called[name]+=len(rays)
        data,n=d.copy(),nz.copy()
        if name=='continuous':
            data[floor.ravel()]+=.01
            data[miss]=np.inf
        return data,n if name=='scan' else -n
    monkeypatch.setattr(score,'visible',capture)
    monkeypatch.setattr(score,'region_masks',lambda *_:dict(tray_floor=floor.ravel(),tray_inner_walls=wall.ravel(),
                                                             tray_rim=rim.ravel()))
    result,work=score.tray_scores(f,{m:m for m in (*score.METHODS,'scan')},tmp_path)
    assert work==71688 and len(called)==4
    assert result['original']['own']['floor']['missing']==0
    row=result['continuous']['all_methods']
    assert row['floor']['missing']==int(miss.sum())
    assert row['recess']['scan_minus_candidate']==pytest.approx(-.01)
    assert row['wall']['absolute_inclination']['quantiles']==[0.]*4
    assert row['floor_detail']['retained']<row['floor_detail']['reference']
    assert row['floor_detail']['absolute_relief_error']['quantiles'][0]==pytest.approx(0.,abs=1e-12)
    assert score.winding_error(np.eye(3),-np.eye(3)).tolist()==[180.]*3


def test_held_common_support_excludes_misses():
    a=np.array([1.,2.,3.]);b=np.array([.9,2.2,np.inf]);n=np.tile([0.,0.,1.],(3,1))
    r=score.regional_scores(b,a,-n,n,-n,dict(whole=np.isfinite(b)))
    region=score.pool_regions([r['whole']],3)
    assert region['common']==2 and region['missing']==1 and region['coverage']==2/3
    assert region['signed_normal_degrees']['quantiles']==[180.]*4
    assert region['signed_depth_scan_minus_candidate']['quantiles'][0]==pytest.approx(-.05)


def test_extract_dispatch_rejects_another_arms_receipt(monkeypatch):
    f=frozen()
    monkeypatch.setattr(gate,'approval',lambda *_:None)
    monkeypatch.setattr(runtime,'validate_runtime',lambda *_:None)
    seen=[]
    monkeypatch.setattr(native,'geometry_endpoint',lambda *args:seen.append(args[2]['study_arm']))
    receipt=dict(study_arm='continuous',
                 prefix_gate=dict(passed=True,archive=f['prefix']['continuous']['identity']))
    monkeypatch.setattr(gate,'read',lambda path:receipt)
    def runner(plan,args,authorize):
        assert args.phase=='geometry_extract'
        native.geometry_endpoint(plan,args,{},None,None,None,None,None)
    monkeypatch.setattr(gate.parent,'native',runner)
    gate.native(f,SimpleNamespace(phase='continuous-extract'))
    assert seen==['continuous']
    receipt['study_arm']='original'
    with pytest.raises(SignatureError,match='approved Gate 34 arm'):
        gate.native(f,SimpleNamespace(phase='continuous-extract'))
    assert seen==['continuous']


def test_full_held_scoring_keeps_archived_gate31_normals_and_counts(tmp_path,monkeypatch):
    from benchmarks.bell_nero_gate29 import item

    h,w=2,3
    monkeypatch.setattr(score,'APPEARANCE_SIZE',(h,w))
    names=[f'{c}.jpg' for c in gate.SCAN_CAMERAS]
    poses=np.broadcast_to(np.column_stack((np.eye(3),np.zeros(3))),(10,3,4))
    cal=tmp_path/'cal.npz'
    np.savez_compressed(cal,filenames=names,camera_ids=gate.SCAN_CAMERAS,pose=poses,K=np.broadcast_to(np.eye(3),(10,3,3)))
    scan_depth=np.array([1.,1.,1.,np.inf,np.inf,np.inf]).reshape(h,w)
    norm=np.broadcast_to([0.,0.,-1.],(h,w,3))
    for c in gate.SCAN_CAMERAS:
        np.savez_compressed(tmp_path/f'geometry-camera-{c}.npz',reference_depth=scan_depth,
                            reference_normal=norm,reconstructed_depth=scan_depth,reconstructed_normal=norm)
    predictions={'original':np.array([1.,.9,1.,1.,np.inf,np.inf]),
                 'continuous':np.array([1.2,np.inf,1.,np.inf,np.inf,np.inf])}
    monkeypatch.setattr(score,'visible',lambda scene,ray:(predictions[scene],-norm.reshape(-1,3)))
    f=dict(held_calibration=str(cal),held_calibration_identity=item(cal),
           split={'held_view_nvs':list(map(list,zip(names,gate.SCAN_CAMERAS)))},
           offline={'held_primary_rays':120})
    result,work=score.held_scores(f,{k:k for k in train.ARMS},tmp_path,tmp_path)
    assert work==120
    for arm,n_missing,n_excess in (('original',0,10),('continuous',10,0),('gate31',0,0)):
        pooled=result['pooled'][arm]
        assert pooled['support']['missing']==n_missing and pooled['support']['excess']==n_excess
        assert pooled['all_methods']['whole']['common']==20
        assert pooled['all_methods']['whole']['signed_normal_degrees']['quantiles']==[0.]*4
