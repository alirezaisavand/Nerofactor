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
    assert set(training.boundary_test()) == {'fixed','learned','replay'}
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
    assert s.index('verify reuse-reference 1200')<s.index('verify verify-replay 600')<start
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
    f = dict(v1,limits=dict(v1['limits'],native_compatibility_calls=512,native_compatibility_shadow_slots=18874368),
             quadrature=dict(v1['quadrature'],native_authored=plan.NATIVE_AUTHORED))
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


def test_revision_preserves_arms_and_original_training_and_held_work():
    old = plan.g.read(plan.ROOT/'docs/protocols/SPHERE_STAGE2_IDENTIFIABILITY_V2.freeze.json')
    new = plan.g.read(plan.ROOT/plan.FREEZE)
    for key in ('roles','panel','recipe','training_work','support','scoring','quadrature','held_counts','image','backend'):
        assert new[key]==old[key]
    for key,value in old['resources'].items():
        if key not in ('reference_seconds','whole_seconds'):
            assert new['resources'][key]==value
    assert new['trainer_sha256']['fixed']==old['trainer_sha256']['fixed']
    assert new['trainer_sha256']['learned']==old['trainer_sha256']['learned']
    assert new['replay_work']['shader_calls']==126
    assert new['replay_work']['shadow_rays']==91693056
    assert new['limits']['replay_optimizer_updates']==115 and new['limits']['replay_attempts']==116
    assert new['limits']['pretraining_directions']==new['limits']['native_compatibility_calls']==0
    assert new['quadrature']['native_authored']==plan.NATIVE_AUTHORED


def test_fixed_hdr_forward_and_directional_finite_differences():
    torch = pytest.importorskip('torch')
    from experiments.analyze_sphere_stage2_reference import lookup_numpy
    from experiments.sphere_stage2_held import hdr_lookup
    from scientific_variants.sphere_fixed_hdr_v3 import lookup

    h = np.random.RandomState(6033).uniform(.01,4,(8,16,3)).astype('f4')
    # Interior, both sides of the seam, the seam, both near poles, both exact poles.
    ds = np.array([[.41,.29,.83],[-1.,1e-6,.23],[-1.,-1e-6,.23],[-1.,0.,.23],
                   [1e-4,2e-4,1.],[1e-4,2e-4,-1.],[0.,0.,1.],[0.,0.,-1.]],dtype='f4')
    direction = torch.tensor(ds,requires_grad=True)
    hdr = torch.tensor(h)
    weight = torch.tensor([.5,.2,-.1])
    value = lookup(torch,hdr,direction)
    expected = lookup_numpy(h,ds.astype('f8'))
    np.testing.assert_allclose(value.detach().numpy(),expected,atol=1e-7,rtol=1e-7)
    old = hdr_lookup(torch,hdr,direction.detach(),False).numpy()
    np.testing.assert_allclose(value.detach().numpy(),old,atol=3e-6,rtol=1e-6)
    (value*weight).sum().backward()
    actual = direction.grad.numpy()
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(actual[-2:],np.zeros((2,3)))
    # Use independent FP64 texture math. Omit exact poles where longitude is undefined.
    eps = np.array([1e-7]*4+[1e-9]*2)[:,None]
    test = ds[:6].astype('f8')
    deriv = []
    for axis in np.eye(3):
        up = lookup_numpy(h,test+eps*axis)
        down = lookup_numpy(h,test-eps*axis)
        deriv.append(((up-down)/(2*eps))@weight.numpy())
    np.testing.assert_allclose(actual[:6],np.stack(deriv,axis=-1),atol=2e-6,rtol=6e-6)
    np.testing.assert_allclose(actual[1],actual[2],atol=6e-6,rtol=6e-6)


def test_hdr_witness_observes_original_failure_without_replacing_gradients(tmp_path):
    torch = pytest.importorskip('torch')
    from experiments.sphere_stage2_held import hdr_lookup
    from scientific_variants.sphere_fixed_hdr_v3 import lookup

    for corrected,render in ((False,lambda t,h,d:hdr_lookup(t,h,d,False)),(True,lookup)):
        out = tmp_path/str(corrected)
        out.mkdir()
        acq = object.__new__(training.Acquisition)
        acq.args = SimpleNamespace(output=out)
        acq.save_npz = lambda path,**z: np.savez(path,**z)
        d = torch.tensor([[1e-4,0.,1.],[.5,.25,.75]],requires_grad=True)
        h = torch.arange(1,97,dtype=torch.float32).reshape(4,8,3)
        rgb = render(torch,h,d)
        acq.observe_hdr(torch,d,rgb)
        rgb.sum().backward()
        assert bool(torch.isfinite(d.grad).all())==corrected
        with np.load(out/'hdr-gradient-witness.npz') as z:
            assert z['step']==plan.FAIL_STEP
            assert z['counts'].tolist()==([2,0,0,0] if corrected else [2,1,0,1])
            assert z['output_adjoint_finite'].all()
        assert acq.observed_hdr==corrected


def test_reuse_rebinds_unchanged_v2_datasets(tmp_path):
    from experiments import sphere_stage2_identifiability_replay as replay

    f = plan.g.read(plan.ROOT/plan.FREEZE)
    prior = Path(f['v2_reference']['root'])
    if not prior.is_dir():
        pytest.skip('Host-only V2 references')
    args = SimpleNamespace(commit='fixture',freeze_sha256='fixture',authorization_sha256='fixture')
    replay.reuse_reference(f,args,tmp_path)
    for source in ('beckmann','cycles'):
        original = plan.g.read(prior/'data'/source/'admission.json')
        rebound = plan.g.read(tmp_path/'data'/source/'admission.json')
        assert original['files']==rebound['files']
        assert original['reference_receipt']==rebound['reference_receipt']
        assert rebound['protocol']==plan.PROTOCOL
    assert (tmp_path/'reference/receipt.json').read_bytes()==(prior/'reference/receipt.json').read_bytes()


def test_replay_verifier_requires_matching_prefix_and_localizes_old_lookup(tmp_path):
    from shutil import copyfile
    from experiments import sphere_stage2_identifiability_replay as replay

    g = plan.g
    f = g.read(plan.ROOT/plan.FREEZE)
    prior = Path(f['v2_reference']['root'])
    if not prior.is_dir():
        pytest.skip('Host-only V2 replay evidence')
    args = SimpleNamespace(commit='fixture',freeze_sha256='fixture',authorization_sha256='fixture')
    source = prior/'B-K/Final-Ambient-Joint'
    destination = tmp_path/'B-K-replay/Final-Ambient-Joint'
    destination.mkdir(parents=True)
    for name,item in f['v2_reference']['prefix_files'].items():
        copyfile(g.check(source/name,item),destination/name)
    data = tmp_path/'data/beckmann'
    data.mkdir(parents=True)
    copyfile(prior/'data/beckmann/admission.json',data/'admission.json')
    receipt = g.read(source/'recovery.json')
    g.write(destination/'recovery.json',dict(receipt,**run.context(args)))
    (tmp_path/'B-K-replay-exit-code.txt').write_text('0\n')
    (tmp_path/'B-K-replay-container-absent.txt').write_text('absent\n')
    witness = destination/'hdr-gradient-witness.npz'
    np.savez(witness,step=np.array(plan.FAIL_STEP),rows=np.array([0]),counts=np.array([512,1,0,1]),
             input_adjoint_finite=np.array([[False,False,False]]),
             output_adjoint_finite=np.array([[True,True,True]]))
    replay.verify_replay(f,args,tmp_path)
    result = g.read(tmp_path/'replay-verification.json')
    assert result['admitted'] and result['rounded_pole_nonfinite_direction_adjoints']==1
    with (destination/'gaussian-tapes.jsonl').open('a') as out:
        out.write('{}\n')
    with pytest.raises(ValueError,match='prefix random input differs'):
        replay.prefix_check(f,destination,corrected=False)
