"""CPU checks of the exact NeRO Stage II sources, mounts, and numerical inputs."""
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from benchmarks import bell_nero_gate30 as g
from experiments import bell_nero_gate30_evaluate as evaluation
from experiments.bell_nero_gate30_train import material_camera_method, state_mesh_sha
from experiments.bell_nero_gate29_train import adapter, definitions, boundaries
from infrastructure.signatures import SignatureError
from test_bell_nero_gate29 import official_class


@pytest.fixture(scope='module')
def freeze():
    return g.plan(g.digest(g.ROOT/g.FREEZE))


def test_frozen_mesh_and_fitting_isolation(freeze,tmp_path):
    from benchmarks.bell_geometry_e11 import mesh_arrays

    g.preflight(freeze)
    frozen=g.ROOT/g.FREEZE
    (tmp_path/'freeze.json').write_bytes(frozen.read_bytes())
    g.stage(freeze,tmp_path)
    g.parent.shipped_official(freeze,tmp_path/'official')
    vertices,faces=mesh_arrays(tmp_path/'stage2-mesh.ply')
    assert state_mesh_sha(vertices,faces)==freeze['mesh']['native_arrays_sha256']
    assert len(faces)==freeze['mesh']['source_faces']-10

    root=tmp_path/'worker'
    sha=g.digest(frozen)
    minimal=g.training_packet(freeze,sha)
    assert g.training_plan(root,sha)==minimal
    with pytest.raises(SignatureError,match='Unexpected immutable training packet'):
        g.training_plan(root,'foreign')
    foreign=root/'held-truth.npz'
    foreign.touch()
    with pytest.raises(SignatureError,match='Unexpected files in isolated training code'):
        g.training_plan(root,sha)
    foreign.unlink()
    assert set(minimal)==set(g.TRAIN_FIELDS)|{'mesh','parent_freeze_sha256'}
    auth=g.authorization(freeze,'exact-commit',sha)
    assert auth==g.authorization(minimal,'exact-commit',sha)
    assert auth['reference_integrations']==auth['historical_checkpoint_loads']==0
    assert auth['owned_cpu_checkpoint_steps']==[1000,10000,100000]
    assert not any(x in json.dumps(minimal) for x in ('evaluation_inputs','calibrations-safe','L1','reference/'))
    worker=subprocess.run(['python3','-I','-B',str(root/'experiments/bell_nero_gate30.py'),'--help'],
                          capture_output=True,text=True,check=True)
    assert 'preflight,stage,train,held-10000,held-100000,verify' in worker.stdout
    shell=(frozen.parents[2]/'experiments/run_bell_nero_gate30.sh').read_text()
    before,rest=shell.split('launch train ',1)
    fit,held=rest.split('for step in ',1)
    assert 'src=$out/$phase,dst=/outputs' in before and 'src=$out,dst=/outputs' not in shell
    assert fit.count('--mount')==1 and '/worker' in fit
    assert 'src=$rgb,dst=/inputs/training,readonly' in fit
    assert all(f'src=${key}' not in fit for key in ('oracle','acquisition','gate23'))
    assert 'dst=/inputs/oracle,readonly' in held and 'dst=/inputs/training-result,readonly' in held
    assert 'tmux new-session -d' in before and 'trap finalize_host EXIT' in before


def test_official_material_camera_batches_all_123_poses(freeze,record_property):
    import torch
    import torch.nn.functional as F

    official=Path(freeze['official_root'])
    klass=official_class(official/'network/renderer.py','NeROMaterialRenderer',
        {'get_human_coordinate_poses','_construct_ray_batch','_warn_ray_tracing'},dict(torch=torch,F=F,np=np))
    model=klass()
    model.cfg={'fixed_camera':False}
    original=model.get_human_coordinate_poses
    repaired=material_camera_method(klass.get_human_coordinate_poses)
    root=Path(freeze['rgb_root'])
    cams=adapter.validate_rgb_root(root,freeze['rgb_files'],freeze['splits'],freeze['calibration_subset_sha256'])
    pose,k=(torch.from_numpy(np.stack(a)) for a in zip(*cams.values()))
    expected=torch.cat([original(pose[j:j+1]) for j in range(123)])
    actual=repaired(model,pose)
    error=float((actual-expected).abs().max())
    assert actual.shape==(123,3,4) and error<=2e-6
    record_property('human_pose_max_abs',error)
    seen=[]
    def trace(o,d,cpu):
        assert cpu and o.is_cpu and d.is_cpu
        seen.append((o,d))
        return o, -d, torch.ones(len(o),1), torch.ones(len(o),1,dtype=torch.bool)
    model.trace_in_batch=trace
    model.get_human_coordinate_poses=lambda p:repaired(model,p)
    # Check the exact complete-batch arithmetic on an inexpensive 2x3 test
    # raster for each camera. The authorized run checks the real 128² raster.
    result=model._construct_ray_batch(dict(imgs=torch.zeros(122,3,2,3),poses=pose[:122],Ks=k[:122]))
    from audits.bell_calibration_e11 import rays
    target=[np.concatenate(a) for a in zip(*(rays(*value,2,3) for value in list(cams.values())[:122]))]
    errors=[float(np.max(abs(x.numpy()-v))) for x,v in zip(seen[0],target)]
    record_property('ray_max_abs',errors)
    assert len(seen)==1 and len(result['rgb'])==122*6 and max(errors)<=2e-6
    torch.testing.assert_close(result['human_poses'],expected[:122].repeat_interleave(6,0),atol=2e-6,rtol=0)
    _,sites=boundaries(official/'train/trainer.py')
    lines=(official/'train/trainer.py').read_text().splitlines()
    assert lines[sites['before_optimizer']-1].strip()=='self.optimizer.step()'
    assert lines[sites['before_backward']-1].strip()=='loss.backward()'


def test_ggx_cosine_uses_native_distribution_geometry_and_fresnel(freeze,record_property):
    import torch
    import torch.nn.functional as F
    path=Path(freeze['official_root'])/'network/field.py'
    namespace=dict(torch=torch,F=F,np=np)
    namespace['saturate_dot']=definitions(path,{'saturate_dot'},**namespace).saturate_dot
    cls=official_class(path,'MCShadingNetwork',
        {'distribution_ggx','geometry_schlick','geometry_schlick_ggx',
         'fresnel_schlick','fresnel_schlick_directions'},namespace)
    shader=cls()
    t=lambda x:torch.tensor(x,dtype=torch.float64)
    n=t([[0,0,1]]).repeat(6,1)
    wo=F.normalize(t([[0,0,1],[.6,0,.8],[1,0,1e-8],[.2,.3,.5],[1,0,0],[.2,0,-.8]]),dim=-1)
    wi=F.normalize(t([[.1,.2,1],[-.4,0,.8],[0,1,1e-6],[0,0,1]])[None].repeat(6,1,1),dim=-1)
    a=t([[.0016],[.04],[.17],[.99],[.03],[.2]])
    color=t([[.23,.71,.95]]).repeat(6,1)
    metal=t([[0],[.23],[.49],[1],[.78],[0]])
    fd,fs=evaluation.ggx_cosine(torch,wi,wo,n,a,color,metal)
    f0=.04*(1-metal)+metal*color
    fresnel,h,_=shader.fresnel_schlick_directions(f0[:,None],wo[:,None],wi)
    dot=namespace['saturate_dot']
    nv=dot(wo,n)[:,None]
    nl=dot(wi,n[:,None])
    native=shader.distribution_ggx(dot(h,n[:,None]),a[:,None])*shader.geometry_schlick(nv,nl,a[:,None])
    denominator=torch.where(nv>0,4*nv,torch.ones_like(nv))
    spec=fresnel*native/denominator
    assert float((fs-spec).abs().max())<=2e-14
    assert torch.equal(fs[-2:],torch.zeros_like(fs[-2:]))
    torch.testing.assert_close(fd,color[:,None]*(1-metal[:,None])*nl/np.pi,atol=2e-14,rtol=0)
    record_property('ggx_component_max_abs',float((fs-spec).abs().max()))


def test_saved_targets_and_reporting_dispatch(freeze,tmp_path):
    # Exercise the actual report with archived Gate 23 arrays substituted for
    # pending NeRO arrays. No neural forward, checkpoint or reference rendering.
    from experiments.bell_illumination_reference_gate15 import convergence
    from experiments.cat_confirmation_render_gate18 import solve as paired
    endpoint=tmp_path/'held-10000'
    endpoint.mkdir()
    project=lambda name:evaluation.numbers(evaluation.input_path(freeze,'gate23',name))
    for c in freeze['splits']['held_view_nvs']:
        r,label,targets=evaluation.truth_fields(freeze,c)
        for z in targets.values():
            assert len(z['pixels'])==r['hit'].sum()
            assert all(v['passed'] for v in convergence(z,('truth',))['truth'].values())
        archived=project(f'held/camera-{c}.npz')
        p=archived['pixels']
        full=evaluation.raster(archived['components'][1,:,0],p)
        cp=project(f'Final-Ambient-Joint/step-10000/camera-{c}/materials.npz')
        z=archived|dict(components=archived['components'][:,:,:3])
        # Replay the same paired dispatch on deterministic numeric captures.
        # Values are identical by construction at the two resolutions.
        def fetch(ids,grid,kind):
            rows=ids['rows']
            return dict(pixels=ids['pixels'],grid=np.array(grid),
                        components=z['components'][1,rows],visibility=np.zeros(len(rows),np.int64))
        state,refined,gates=paired(p,fetch,g.ROLES,0,128)
        assert not refined and all(q['passed'] for part in gates.values() for q in part.values())
        np.testing.assert_array_equal(state['components'][1],z['components'][1])
        evaluation.capture(endpoint/f'camera-{c}.npz',**z)
        evaluation.capture(endpoint/f'native-{c}.npz',pixels=p,position=r['positions'][p],
            normal=r['normals'][p],depth=r['depth'][p],alpha=np.full(len(p),.08),full=full,
            direct=full,inner=np.zeros_like(full),srgb=cp['rgb_pr'].reshape(-1,3),
            rgb_target=cp['rgb_gt'].reshape(-1,3),albedo=cp['kd'].reshape(-1,3)[p],
            metallic=cp['metallic'].reshape(-1,1)[p])
    evaluation.capture(endpoint/'illumination.npz',**project('Final-Ambient-Joint/step-10000/illumination.npz'))
    evaluation.compare(freeze,tmp_path,endpoint)
    report=g.read(tmp_path/'held-10000-comparison.json')
    assert report['pooled_scalars']['NeRO']==report['pooled_scalars']['Gate23']
    assert set(report['cameras'])==set(freeze['splits']['held_view_nvs'])
    assert (tmp_path/'held-10000-third.pdf').stat().st_size>1000
    assert len([r for r in report['pooled'] if r['method']=='NeRO' and r['route']=='third'
                and r['component']=='RGB' and r['scope']=='common_valid'])==1
