"""Bounded CPU/source checks for the archived comparison and 150k route."""
import ast
from copy import deepcopy
import inspect

import numpy as np
import pytest

from experiments import analyze_bear_gate34_previews as previews, analyze_bear_screen_gate34 as score
from experiments import bear_full_endpoint_gate34 as full, bear_screen_gate34 as gate, bear_screen_gate34_train as train
from experiments.bear_gate31_native import geometry_endpoint
from infrastructure.signatures import SignatureError


def frozen():
    return gate.plan(gate.digest(gate.ROOT/gate.FREEZE))


def test_distinct_stop_horizon_and_exact_frozen_work():
    f=frozen()
    parent=full.plan(gate.PARENT_SHA)
    assert parent['updates_per_arm']==300000 and f['updates_per_arm']==150000
    assert f['work']['geometry_train']['training_rays']==76800000
    assert f['work']['geometry_extract']==parent['work']['geometry_extract']
    assert f['prefix']==parent['prefix'] and f['offline']==parent['offline']
    a=gate.authorization(f,'fixture',gate.digest(gate.ROOT/gate.FREEZE))
    assert list(a['owned_cpu_checkpoint_reads'].values())==[[1000],[150000],[1000],[150000]]
    assert a['continuation_updates']==a['historical_checkpoint_reads']==0
    assert a['scheduler_end']==300000
    code=train.geometry_train()
    assert 't.lr_manager.end_iter==HORIZON' in code and 'cfg[\'total_step\']==g.STEP' in code
    assert 'state.capture(t,owned[\'train_iter\'],step,item)' in code
    assert 'before_backward\' and vals[\'step\']<1000' in code
    binding=train.native_binding()
    assert 'total_step=STOP' in binding and 'validation_calls=150' in binding
    compile(code,'screen-generated-trainer','exec')
    compile(binding,'screen-generated-binding','exec')


def test_screen_projection_is_lossless_except_stop_metadata():
    report=dict(scheduler=dict(end_iter=300000),effective_trainer=dict(total_step=150000),
                effective_renderer=dict(total_step=150000))
    before=deepcopy(report)
    view=train.comparable_receipt(report)
    assert report==before and view['effective_trainer']['total_step']==300000
    assert view['effective_renderer']['total_step']==300000
    report['scheduler']['end_iter']=150000
    with pytest.raises(SignatureError,match='scheduler horizon'):
        train.comparable_receipt(report)


def test_pinned_extraction_changes_only_endpoint_binding():
    source=inspect.getsource(geometry_endpoint)
    derived=gate.extraction_source()
    assert ast.dump(ast.parse(derived.replace('STOP','300000')))==ast.dump(ast.parse(source))
    compile(derived,'screen-native-endpoint','exec')


def test_second_shuffle_order_and_recorded_rng_replay():
    torch=pytest.importorskip('torch')
    generator=torch.Generator(device='cpu').manual_seed(6033)
    begin=[]
    end=[]
    order=torch.arange(2048)
    for _ in range(2):
        begin.append(generator.get_state())
        order=order[torch.randperm(len(order),generator=generator,device='cpu')]
        end.append(generator.get_state())
    global_before=torch.get_rng_state()
    np.testing.assert_array_equal(train.compose_order(torch,begin,end,len(order)),order.numpy())
    assert torch.get_rng_state().equal(global_before)
    assert train.FIRST_WRAP==132095 and train.cursor_at(150000)==9167360
    with pytest.raises(SignatureError,match='Shuffle generator'):
        train.compose_order(torch,begin,list(reversed(end)),len(order))


def test_screen_validation_has_150_natural_rows(tmp_path):
    p=tmp_path/'val.txt'
    row='val camera-psnr 18.5 camera-ssim 0.4\n'
    p.write_text(row*150)
    rows=score.validation_rows(p)
    assert rows[0]['step']==1000 and rows[-1]['step']==150000
    p.write_text(row*300)
    with pytest.raises(SignatureError,match='Incomplete validation'):
        score.validation_rows(p)


def test_preview_angle_measures_intersection_excluding_background():
    a=dict(normal=np.uint8([[[255,128,128],[0,128,128],[127,255,127]]]),
           opacity=np.array([[.8,.6,.2]]))
    b=dict(normal=np.uint8([[[128,255,128],[0,128,128],[127,128,255]]]),
           opacity=np.array([[1.,.2,1.]]))
    measured=previews.contrast(a,b,(0,0,3,1),True)
    assert measured['common_normal_support']==1 and measured['only_first']==measured['only_second']==1
    assert measured['decoded_direction_change_degrees']['p50_p95'][0]==pytest.approx(90,abs=.5)


def test_screen_stages_both_freezes_and_only_numeric_prefixes(tmp_path):
    f=frozen()
    gate.stage(f,tmp_path)
    root=tmp_path/'runtime-source'
    assert (root/full.FREEZE).is_file() and (root/gate.FREEZE).is_file()
    assert not list(root.rglob('*.pth'))
    assert set(p.name for p in (tmp_path/'continuous-prefix-input').iterdir())==set(full.PREFIX_FILES)
    launcher=(gate.ROOT/'experiments/run_bear_screen_gate34.sh').read_text()
    assert '${BEAR_GATE34_SCREEN_AUTH:?}' in launcher and 'src=$out/$arm-train,dst=/inputs/G,readonly' in launcher


def test_real_screen_native_dispatch_binds_150k_endpoint(monkeypatch):
    from types import SimpleNamespace
    from experiments import bear_gate31_native as body
    from experiments import bell_illumination_reference_gate15 as runtime

    f=frozen()
    checked=[]
    monkeypatch.setattr(gate,'approval',lambda plan,args,path:checked.append(plan['updates_per_arm']))
    monkeypatch.setattr(runtime,'validate_runtime',lambda *_:None)
    def runner(plan,args,authorize):
        assert plan['study_arm']=='original' and args.phase=='geometry_extract'
        endpoint=inspect.getclosurevars(body.geometry_endpoint).nonlocals['endpoint']
        assert endpoint.__globals__['STOP']==150000
        assert body.geometry_train is train.geometry_train and body.run_geometry is train.run_geometry
        authorize(plan,args,None)
    monkeypatch.setattr(full.parent,'native',runner)
    gate.native(f,SimpleNamespace(phase='original-extract'))
    assert checked and all(n==150000 for n in checked)
    assert body.geometry_endpoint is geometry_endpoint
