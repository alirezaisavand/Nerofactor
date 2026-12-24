import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import analyze_sphere_stage2_identifiability as analysis
from experiments import run_sphere_stage2_identifiability as run
from experiments import sphere_stage2_identifiability as plan
from experiments import train_sphere_stage2_identifiability as training
from experiments import train_sphere_stage2_transfer as parent


def test_generated_trainer_keeps_optimization_arithmetic():
    assert set(training.boundary_test()) == {'fixed','learned'}
    assert training.trainer_source(False) == parent.trainer_source()
    source = training.trainer_source(True)
    assert " or (lighting_arm!='D1' and name.startswith('outer_light.'))" not in source
    assert "optimizer_source = SimpleNamespace(parameters=lambda: (p for p in shader.parameters() if p.requires_grad))" in source
    assert ast.parse(source)
    assert set(plan.ARMS.values()) == {(s,l) for s in ('beckmann','cycles') for l in ('fixed','learned')}


def test_panel_incidence_support_and_index_stream():
    ids = np.arange(100)
    cosine = np.linspace(.01,.99,100)
    result = plan.select_panel(ids,cosine)
    assert len(result)==len(set(result))==32
    np.testing.assert_array_equal(np.bincount(np.searchsorted(plan.INCIDENCE_EDGES,cosine[result])),[8]*4)
    assert set(plan.PROBE_VIEWS)<=set(plan.pair.FIT)
    assert not (set(plan.TRAINING_CAMERAS)&set(plan.pair.HELD))
    assert plan.index_sha256()==plan.dense.index_hash(2848)


def test_authored_pointwise_ambient_inverse_and_all_physical_perturbations():
    torch = pytest.importorskip('torch')
    xyz = np.array([[.4,.2,.2],[.2,.4,-.3],[.001,.02,.5]],np.float32)
    n = xyz/np.linalg.norm(xyz,axis=1,keepdims=True)
    view = dict(position=xyz,normals=n,pixel_indices=np.arange(len(n)))
    field = run.authored(view)
    q,_,err = run.authored_ambient_tensor(torch,torch.tensor(n),
        torch.tensor(field['widths_major_minor'],dtype=torch.float32),
        torch.tensor(field['axis'],dtype=torch.float32))
    assert err < 1e-6
    np.testing.assert_allclose(np.linalg.eigvalsh(q.numpy()),field['widths_major_minor'][:,::-1]**2,atol=1e-7)
    for name in plan.PERTURBATIONS:
        perturbed = plan.perturb(field,n,name,1)
        assert any(np.any(perturbed[k]!=field[k]) for k in field)
        np.testing.assert_allclose(np.sum(perturbed['axis']*n,axis=1),0,atol=1e-6)
    with pytest.raises(ValueError):
        plan.perturb(field,n,'green',-1)


def test_sensitivity_requires_resolved_signal_on_same_geometry():
    shape = (2,24,1,3,3)
    base = dict(components=np.ones(shape),fine_replicates=np.ones(shape))
    changed = dict(components=np.ones(shape)*1.01,fine_replicates=np.ones(shape)*1.01)
    cases = {n+'-plus':changed for n in plan.PERTURBATIONS}
    cases.update({n+'-minus':base for n in plan.PERTURBATIONS if n!='green'})
    assert run.sensitivity(base,cases)['passed']
    cases['major-plus'] = base
    assert not run.sensitivity(base,cases)['passed']


def test_route_residuals_and_factorial_interaction():
    target = np.ones((2,2,3,3))
    # A material residual of +.2 and illumination residual of -.1.
    prediction = np.stack((target[:,0]*1.1,target[:,0]*1.2,target[:,1]*.9),axis=1)
    score = analysis.compare_routes(prediction,target,target,np.array([True,False]))
    assert np.isclose(score['routes']['original_vs_Beckmann']['RGB']['RMSE'],.2)
    assert np.isclose(score['routes']['novel_vs_Cycles']['RGB']['RMSE'],.1)
    assert score['routes']['novel_vs_Cycles']['RGB']['scalars']==3
    assert score['material_light']['RGB']['twice_inner_products'][2]<0
    assert analysis.contrasts(dict(zip(plan.ARMS,(1,2,4,8))))['interaction']==3


def test_launcher_fit_mount_and_stop_boundary():
    s = (plan.ROOT/'experiments/run_sphere_stage2_identifiability.sh').read_text()
    start = s.index('for arm in B-K B-L C-K C-L')
    end = s.index('run_native held held',start)
    text = s[start:end].split('\ndone\n')[0]
    assert 'dst=/inputs/data,readonly' in text and 'dst=/inputs/compatibility,readonly' in text
    assert '[[ "$arm" == *-K ]]' in text and 'dst=/inputs/archive' not in text
    assert s.index('verify verify-reference 1200')<start
    assert '--mount "type=bind,src=$out/$step,dst=/outputs"' in s


def test_real_sealed_panel_when_available():
    freeze = plan.ROOT/plan.FREEZE
    if not freeze.exists():
        pytest.skip('Execution proposal not yet materialized')
    f = plan.g.read(freeze)
    if not Path(f['panel']['path']).is_dir():
        pytest.skip('Host-only sealed observations')
    plan.verify_inputs(f)
    probe = run.probe_panel(Path(f['panel']['path']),f)
    assert len(probe['pixel_indices'])==24
    assert np.all(np.diff(probe['pixel_indices'])>0)
    assert set(probe['camera'])==set(plan.PROBE_VIEWS)


def test_reference_admission_builds_isolated_matched_rgb_datasets(tmp_path,monkeypatch):
    from experiments.train_sphere_stage2_transfer import numeric_view
    from benchmarks import bell_practical_joint_gate23 as gate23

    panel = tmp_path/'panel'
    panel.mkdir()
    (panel/'initial').mkdir()
    for name in ('initial/base.json','initial/ambient.json'):
        (panel/name).write_text('{}')
    np.savez(panel/'geometry.npz',vertices=np.zeros((3,3)),faces=np.array([[0,1,2]]))
    root = tmp_path/'output'
    (root/'reference').mkdir(parents=True)
    (root/'reference/receipt.json').write_text('{}')
    ids = np.array([1,17,22])
    c = plan.pair.FIT[0]
    view = dict(pixel_indices=ids,position=np.ones((3,3)),normals=np.tile([0.,0.,1.],(3,1)),
                outgoing=np.tile([0.,0.,1.],(3,1)),linear_rgb=np.ones((3,3))*.07)
    np.savez(panel/f'{c}.npz',**view)
    f = dict(quadrature=dict(native_authored=plan.NATIVE_AUTHORED),
             panel=dict(path=str(panel),files={x.relative_to(panel).as_posix():plan.g.item(x)
                                               for x in panel.rglob('*') if x.is_file()}))
    monkeypatch.setattr(plan,'TRAINING_CAMERAS',(c,))
    gate = dict(RGB=dict(passed=True,precision_adequate=True))
    ref = dict(validation=dict(native=gate,native_cumulative={'512':gate}))
    states = {f'fit-{c}':dict(pixels=ids,components=np.ones((2,3,1,3,3))*.12)}
    monkeypatch.setattr(analysis,'verify_render',lambda *a: (ref,states))
    args = SimpleNamespace(commit='fixture',freeze_sha256='fixture',authorization_sha256='fixture')
    analysis.admit_reference(f,args,root)
    views = []
    for key,target in [('beckmann',.12),('cycles',.07)]:
        path = root/'data'/key
        receipt = plan.g.read(path/'admission.json')
        files = dict(receipt['files'],**{'admission.json':plan.g.item(path/'admission.json')})
        gate23.verify_files(path,files)
        bound = dict(data_files=files,counts={str(c):3},splits=dict(train=[str(c)]))
        observed = numeric_view(bound,dict(data=path),c)
        np.testing.assert_array_equal(observed['pixel_indices'],ids)
        np.testing.assert_array_equal(observed['linear_rgb'],np.full((3,3),target))
        assert (observed['full_linear_rgb'][0]==0).all()
        views.append(observed)
    for k in ('position','outgoing','normals','pixel_indices'):
        np.testing.assert_array_equal(views[0][k],views[1][k])
    assert {p.name for p in (root/'compatibility').iterdir()}=={'public-admission.json','public-identity.json'}


def authored_fixture(values):
    policy = plan.NATIVE_AUTHORED
    return dict(pixels=np.arange(24),ambient_chart_maximum_absolute=np.array(0.),
                components=values,seeds=np.arange(policy['draws'])[:,None]
                +[policy['specular_seed_start'],policy['diffuse_azimuth_seed_start']])


def test_prefix_agreement_and_precision_use_the_frozen_arithmetic():
    from benchmarks.neural_observation_e16 import compatibility

    # The first 32 draws have a noisy mean. Later draws stabilize it.
    reference = np.full((24,3,3),.2)
    samples = np.broadcast_to(reference,(512,24,3,3)).copy()
    samples[:32:2] += .1
    samples[1:32:2] -= .1
    baseline = dict(pixels=np.arange(24),components=np.broadcast_to(reference[:,None],(2,24,1,3,3)))
    z = authored_fixture(samples)
    history = run.author_gate_history(z,baseline,plan.NATIVE_AUTHORED)
    assert list(history)==['32','64','128','256','512']
    assert history['32']['RGB']==compatibility(samples[:32,:,2],reference[:,2],
                                               np.zeros_like(reference[:,2]),.001,.02)
    assert not history['32']['RGB']['precision_adequate']
    assert history['512']['RGB']['passed']
    cutoff = history['32']['RGB']['empirical_SE_limit']
    assert all(x['RGB']['empirical_SE_limit']==cutoff for x in history.values())
    with pytest.raises(ValueError):
        compatibility(samples[:64,:,2],reference[:,2],np.zeros_like(reference[:,2]),.001,.02)
    z['seeds'][400] = z['seeds'][0]
    with pytest.raises(AssertionError):
        run.author_gate_history(z,baseline,plan.NATIVE_AUTHORED)


def test_native_authored_loop_extends_the_v1_seed_prefix(monkeypatch):
    from experiments import bell_neural_material_e16, cat_diffuse_compatibility_gate18
    from infrastructure import material_recovery_e13_evaluation, sphere_replay

    seed_cpu,seed_cuda,observed,charged = [],[],[],[]
    torch = SimpleNamespace(manual_seed=seed_cpu.append, cuda=SimpleNamespace(manual_seed_all=seed_cuda.append),
                            as_tensor=lambda x,**kw: x,float32='float32')

    def shade(p,n,o,q,frame,color,metallic,seed,is_train):
        return seed,is_train

    def observe(shader,n,draw,rotated,invoke,torch,watch_row):
        observed.append((draw,rotated,invoke(),watch_row))
        return dict(components=np.zeros((24,3,3)))

    shader = SimpleNamespace(shade_tensor=shade,environment=lambda *a: nullcontext())
    monkeypatch.setattr(run,'shader_model',lambda *a: shader)
    monkeypatch.setattr(run,'authored_ambient_tensor',lambda *a: (None,None,0.))
    monkeypatch.setattr(cat_diffuse_compatibility_gate18,'observe_draw',observe)
    monkeypatch.setattr(bell_neural_material_e16,'state_hash',lambda *a:'initial')
    monkeypatch.setattr(material_recovery_e13_evaluation,'native_tensor_default',lambda *a: nullcontext())
    monkeypatch.setattr(sphere_replay,'evaluation_scope',lambda *a: nullcontext({'RNG_and_modes_restored':True}))
    probe = dict(pixel_indices=np.arange(24),position=None,normals=None,outgoing=None)
    param = dict(widths_major_minor=None,axis=None,color=None,metallic=None)
    capture = run.native_authored(torch,None,None,probe,param,lambda k,n: charged.append((k,n)),plan.NATIVE_AUTHORED)
    assert seed_cpu==seed_cuda==[6033,*range(900000,900512)]
    assert observed==[(j,True,(900000+j,False),0) for j in range(512)]
    assert charged==[('shader_calls',1),('shadow_slots',24*1536)]*512
    np.testing.assert_array_equal(capture['seeds'][:32,1],np.arange(1900000,1900032))
    assert capture['seeds'][-1].tolist()==[900511,1900511]


def test_failed_final_prefix_is_verified_without_fitting_admission(tmp_path):
    from shutil import copyfile
    from benchmarks import bell_practical_joint_gate23 as m

    v1 = plan.g.read(plan.ROOT/'docs/protocols/SPHERE_STAGE2_IDENTIFIABILITY_V1.freeze.json')
    prior = Path(v1['output'])/'reference'
    if not (prior/'receipt.json').is_file():
        pytest.skip('Host-only V1 authored reference capture')
    original = plan.g.read(prior/'receipt.json')
    args = SimpleNamespace(commit='fixture',freeze_sha256='fixture',authorization_sha256='fixture')
    f = dict(v1,limits=plan.LIMITS,quadrature=dict(v1['quadrature'],native_authored=plan.NATIVE_AUTHORED))
    folder = tmp_path/'reference'
    folder.mkdir()
    outputs = {}
    for name,item in original['outputs'].items():
        if name!='native-authored.npz':
            destination = folder/name
            destination.parent.mkdir(parents=True,exist_ok=True)
            copyfile(plan.g.check(prior/name,item),destination)
            outputs[name] = plan.g.item(destination)
    baseline = m.numeric(folder/'states/authored.npz')
    # This synthetic capture agrees at 32 draws, but its limiting mean is biased.
    actual = np.broadcast_to(baseline['components'][1,:,0],(512,24,3,3)).copy()
    actual[32:] += .02
    z = authored_fixture(actual)
    z['pixels'] = baseline['pixels']
    np.savez(folder/'native-authored.npz',**z)
    outputs['native-authored.npz'] = plan.g.item(folder/'native-authored.npz')
    cumulative = run.author_gate_history(z,baseline,plan.NATIVE_AUTHORED)
    assert cumulative['32']['RGB']['passed'] and not cumulative['512']['RGB']['passed']
    receipt = dict(original,**run.context(args),outputs=outputs,
                   validation=dict(original['validation'],native=cumulative['512'],native_cumulative=cumulative),
                   counters=dict(original['counters'],shader_calls=512,shadow_slots=18874368))
    plan.g.write(folder/'receipt.json',receipt)
    (tmp_path/'reference-exit-code.txt').write_text('1\n')
    (tmp_path/'reference-container-absent.txt').write_text('absent\n')
    analysis.admit_reference(f,args,tmp_path)
    summary = plan.g.read(tmp_path/'authored-compatibility.json')
    assert summary['admission_draws']==512 and not summary['admitted']
    assert summary['cumulative']==cumulative
    assert not (tmp_path/'compatibility').exists()
    assert not (tmp_path/'data').exists()


def test_revision_preserves_all_other_scientific_and_resource_definitions():
    old = plan.g.read(plan.ROOT/'docs/protocols/SPHERE_STAGE2_IDENTIFIABILITY_V1.freeze.json')
    new = plan.g.read(plan.ROOT/plan.FREEZE)
    assert new['protocol']==plan.PROTOCOL and new['output']==str(plan.OUTPUT)
    assert new['quadrature']['native_authored']==plan.NATIVE_AUTHORED
    assert new['limits']['native_compatibility_calls']==512
    assert new['limits']['native_compatibility_shadow_slots']==24*512*1536
    omitted = {'protocol','output','limits','quadrature','sources','previous_execution'}
    assert {k:v for k,v in new.items() if k not in omitted}=={k:v for k,v in old.items() if k not in omitted}
    assert {k:v for k,v in new['limits'].items() if not k.startswith('native_compatibility_')} == {
        k:v for k,v in old['limits'].items() if not k.startswith('native_compatibility_')}
    assert {k:v for k,v in new['quadrature'].items() if k!='native_authored'} == {
        k:v for k,v in old['quadrature'].items() if k!='native_authored'}
    assert set(old['quadrature']['native_authored']) < set(new['quadrature']['native_authored'])
    for k in ('absolute','relative','randomized_diffuse_azimuth'):
        assert new['quadrature']['native_authored'][k]==old['quadrature']['native_authored'][k]
