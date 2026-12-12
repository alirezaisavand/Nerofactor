"""Bounded CPU/source checks for the archived comparison and 150k route."""
import ast
from copy import deepcopy
import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import analyze_bear_gate34_previews as previews, analyze_bear_screen_gate34 as score
from experiments import bear_full_endpoint_gate34 as full, bear_screen_gate34 as gate, bear_screen_gate34_train as train
from experiments.bear_gate31_native import geometry_endpoint
from infrastructure.signatures import SignatureError, require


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


def test_generated_training_completion_uses_frozen_validation_access_count():
    runner=ast.parse(train.geometry_train()).body[0]
    completion=runner.body[-1]
    assert completion.value.args[1].value=='G training did not satisfy the authorized lifecycle or data access budget'
    gate_code=compile(ast.Module(body=[completion],type_ignores=[]),'screen-lifecycle-test','exec')
    for validations in (150,151):
        expected=SimpleNamespace(STEP=validations*1000,LIMITS=dict(validation_calls=validations,periodic_saves=validations))
        accesses=dict(train=dict.fromkeys(('rgb','mask','K','pose'),86),
                      validation=dict(dict.fromkeys(('rgb','mask','K','pose'),1),depth=validations))
        report=dict(adam_returns=expected.STEP,validation_calls=validations,
                    periodic_saves=validations,data_access=accesses)
        scope=dict(require=require,cleanup=[],report=report,g=expected,FIT_CAMERAS=86)
        exec(gate_code,scope)
        accesses['validation']['depth']=300
        with pytest.raises(SignatureError,match='authorized lifecycle or data access budget'):
            exec(gate_code,scope)


def test_generated_screen_verifier_executes_and_labels_gate31_context(tmp_path,monkeypatch):
    from benchmarks.bell_nero_gate29 import read, write

    base=score.full
    batch=tmp_path/'batch'
    batch.mkdir()
    (batch/'image-id.txt').write_text('fixture')
    (tmp_path/'prior-val.csv').write_text('step,psnr\n300000,18.5\n')
    np.savez(tmp_path/'surface-distances.npz',reconstructed_to_scan=[0.],scan_to_reconstructed=[0.])
    prior=dict(initial_state_sha256='seed',effective_renderer=dict(total_step=300000),
               effective_trainer=dict(total_step=300000),effective_shader={},scheduler={},
               optimizer_defaults={},runtime={},mask_policy='fixture',ray_pool_size=1)
    write(tmp_path/'prior-train.json',prior)
    write(tmp_path/'prior-extract.json',dict(geometry=dict(topology_after={},mesh={})))
    current=dict(prior,prefix_gate={'passed':True},work={},wall_seconds=0.,
                 continuation={'fixture':{}},last_validation={'native_PSNR':18.5},
                 effective_trainer=dict(total_step=150000),effective_renderer=dict(total_step=150000))
    extraction=dict(work={},wall_seconds=0.,material_handoff={},inventory={},geometry=dict(topology_after={}))
    for arm in train.full.ARMS:
        train_dir=batch/f'{arm}-train'
        (train_dir/'logs').mkdir(parents=True)
        (train_dir/'logs/val.txt').write_text('val camera-psnr 18.5 camera-ssim 0.4\n'*150)
    monkeypatch.setattr(score,'checked_arm',lambda f,args,batch,arm:(batch/f'{arm}-train',current,extraction,tmp_path))
    monkeypatch.setattr(base,'ROOT',tmp_path)
    monkeypatch.setattr(base,'context_inputs',lambda _:tmp_path)
    monkeypatch.setattr(base,'item',lambda _: {})
    monkeypatch.setattr(base,'check',lambda path,_:path)
    monkeypatch.setattr(base,'metric_scene',lambda path:(path,None,None))
    monkeypatch.setattr(base,'area_samples',lambda v,t,n:np.zeros((n,3)))
    monkeypatch.setattr(base,'distance',lambda scene,points:np.zeros(len(points)))
    monkeypatch.setattr(base,'held_scores',lambda *args:({},0))
    monkeypatch.setattr(base,'tray_scores',lambda *args:({},0))
    monkeypatch.setattr(base,'primary_contrast',lambda _: {})
    monkeypatch.setattr(base,'figures',lambda *args:None)
    f=dict(protocol='fixture',image='fixture',reference_path=str(tmp_path),reference={},regional={},
           context=dict(training={'path':'prior-train.json'},extraction={'path':'prior-extract.json'},
                        validation={'path':'prior-val.csv'},mesh_path=str(tmp_path)),
           offline=dict(surface_samples_per_mesh=1,distance_queries=4))
    args=SimpleNamespace(commit='fixture',freeze_sha256='fixture',authorization_sha256='fixture')
    score.verify(f,args,batch)
    result=read(batch/'comparison/analysis.json')
    context=result['arms']['gate31_context']
    assert (result['screening_endpoint'],result['context_endpoint'])==(150000,300000)
    assert (context['A_completed_updates'],context['Gate31_completed_updates'])==(150000,300000)
    assert context['interpretation']=='Gate 31 is contextual because the endpoint budgets differ'
    assert 'gate31_initial_mask_contrast' not in result['arms']
    assert read(batch/'verification.json')['status']=='complete'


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
