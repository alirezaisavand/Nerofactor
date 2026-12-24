import ast
from pathlib import Path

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
    from types import SimpleNamespace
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
    f = dict(panel=dict(path=str(panel),files={x.relative_to(panel).as_posix():plan.g.item(x)
                                               for x in panel.rglob('*') if x.is_file()}))
    monkeypatch.setattr(plan,'TRAINING_CAMERAS',(c,))
    ref = dict(validation=dict(native=dict(RGB=dict(passed=True,precision_adequate=True))))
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
