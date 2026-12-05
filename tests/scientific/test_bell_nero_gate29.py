"""CPU-only input, routing and saved-array checks for the official Stage I preparation."""
import ast
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import bell_nero_gate29 as g
from experiments import bell_nero_gate29 as worker
from experiments.bell_nero_gate29 import owned_checkpoint_read
from experiments import bell_nero_gate29_train as training
from experiments import verify_bell_nero_gate29 as verification
from infrastructure.signatures import SignatureError


@pytest.fixture(scope='module')
def freeze():
    return g.plan(g.digest(g.ROOT/g.FREEZE))


def source(freeze, name):
    return Path(freeze['official_root'])/name


def test_jit_cache_transport_preserves_frozen_build(freeze,tmp_path,monkeypatch):
    from shutil import copyfile

    origin=Path(freeze['jit_cache_root'])
    copied=tmp_path/'cache'
    worker.stage_jit_cache(freeze,origin,copied)
    expected=freeze['jit_cache']
    assert {p.relative_to(copied).as_posix():g.item(p) for p in copied.rglob('*') if p.is_file()}==expected
    assert {name:(copied/name).stat().st_mtime_ns for name in expected}==freeze['jit_cache_mtime_ns']

    monkeypatch.setattr(worker,'copy2',copyfile)
    with pytest.raises(SignatureError,match='copied cache timestamp differs'):
        worker.stage_jit_cache(freeze,origin,tmp_path/'without-metadata')


def official_class(path, name, methods, namespace):
    tree=ast.parse(path.read_text())
    cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name==name)
    members=[x for x in cls.body if getattr(x,'name',None) in methods]
    assert len(members)==len(methods)
    cls=ast.ClassDef(name=name,bases=[],keywords=[],body=members,decorator_list=[])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[])),
                 str(path),'exec'),namespace)
    return namespace[name]


def test_exact_readonly_inputs_and_mount_boundary(freeze,tmp_path,monkeypatch):
    g.preflight(freeze)
    (tmp_path/'freeze.json').write_bytes((g.ROOT/g.FREEZE).read_bytes())
    g.stage_sources(freeze,tmp_path)
    g.shipped_official(freeze,tmp_path/'official')
    root=tmp_path/'worker'
    assert {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}==(
        set(freeze['training_code'])|{g.FREEZE,'training-worker'})
    assert {p.name for p in (tmp_path/'official'/'assets').iterdir()}=={'bsdf_256_256.bin'}
    worker_py=root/'experiments/bell_nero_gate29.py'
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    import subprocess
    # Execute the actual restricted entry's argument/import boundary.
    result=subprocess.run(['python3','-I','-B',str(worker_py),'--help'],capture_output=True,text=True,check=True)
    assert 'preflight,stage,train,evaluate,verify' in result.stdout
    shell=(g.ROOT/'experiments/run_bell_nero_gate29.sh').read_text()
    train,tail=shell.split('launch train ',1)
    fitting,endpoint=tail.split('launch evaluate ',1)
    assert '/worker' in fitting and fitting.count('--mount')==1 and 'dst=/inputs/training,readonly' in fitting
    assert 'src=$source_code' in train and 'src=$out/$phase,dst=/outputs' in train
    assert 'src=$out,dst=/outputs' not in shell and 'src=$oracle' not in fitting
    assert 'dst=/inputs/oracle,readonly' in endpoint and 'dst=/inputs/training-result,readonly' in endpoint
    assert 'tmux new-session -d' in train and 'trap finalize_host EXIT' in train


def test_glossy_synthetic_rgb_binding_uses_upstream_pixels_and_calibration(freeze):
    from PIL import Image
    root=Path(freeze['rgb_root'])
    split=freeze['splits']
    cameras=training.adapter.validate_rgb_root(root,freeze['rgb_files'],split,freeze['calibration_subset_sha256'])
    filename=source(freeze,'dataset/database.py')
    base=official_class(filename,'BaseDatabase',{'__init__'},dict())
    glossy=official_class(filename,'GlossySyntheticDatabase',{'get_image'},
                          dict(imread=lambda path:np.asarray(Image.open(path))))
    db=SimpleNamespace(BaseDatabase=base,GlossySyntheticDatabase=glossy,random=random)
    color=training.definitions(source(freeze,'utils/base_utils.py'),{'color_map_forward'},np=np)
    ns=training.definitions(source(freeze,'network/renderer.py'),{'build_imgs_info'},BaseDatabase=base,np=np,
                            color_map_forward=color.color_map_forward)
    renderer=SimpleNamespace(parse_database_name=None,get_database_split=None,build_imgs_info=ns.build_imgs_info,
        NeROShapeRenderer=official_class(source(freeze,'network/renderer.py'),'NeROShapeRenderer',{'test_step'},dict()))
    workers=SimpleNamespace(parse_database_name=None,get_database_split=None)
    with training.adapter.bind_acquisition(db,renderer,workers,root,cameras,split) as a:
        data=renderer.parse_database_name('syn/bell',root)
        train,val=renderer.get_database_split(data)
        workers.get_database_split(workers.parse_database_name('syn/bell',root))
        assert train==split['train'] and val==split['validation']
        for name,ids in (('train',train),('validation',val)):
            x=renderer.build_imgs_info(data,ids)
            assert x['imgs'].shape==(len(ids),128,128,3) and x['imgs'].dtype==np.float32
            assert np.array_equal(x['poses'][0],cameras[ids[0]][0])
            assert np.array_equal(x['Ks'][0],cameras[ids[0]][1])
            with a.visiting(name):
                with pytest.raises(SignatureError,match='Unauthorized G view'):
                    data.get_image(split['held_view_nvs'][0])
                with pytest.raises(SignatureError,match='depth/mask'):
                    data.get_mask(ids[0])
                with pytest.raises(SignatureError,match='depth/mask'):
                    data.get_depth(ids[0])
        assert a.data_reads==training.ACCESS and a.split_calls==2
        assert 'get_depth' not in renderer.NeROShapeRenderer.test_step.__code__.co_names
        assert 'render' in renderer.NeROShapeRenderer.test_step.__code__.co_names


def test_native_source_boundaries_and_cpu_rays(freeze):
    import torch
    import torch.nn.functional as F
    root=Path(freeze['rgb_root'])
    cams=training.adapter.validate_rgb_root(root,freeze['rgb_files'],freeze['splits'],
                                          freeze['calibration_subset_sha256'])
    renderer=official_class(source(freeze,'network/renderer.py'),'NeROShapeRenderer',
        {'_construct_ray_batch','_process_ray_batch','near_far_from_sphere','get_human_coordinate_poses'},
        dict(torch=torch,F=F,np=np))
    fixture=renderer()
    fixture.cfg={'fixed_camera':False}
    w=training.ray_witness(fixture,cams,freeze['splits'],torch)
    assert set(w)=={freeze['splits']['train'][0],freeze['splits']['train'][-1],'58'}
    assert all(item['max_direction']<=2e-6 and item['max_origin']<=2e-6 for item in w.values())
    trainer=source(freeze,'train/trainer.py')
    _,site=training.boundaries(trainer)
    lines=trainer.read_text().splitlines()
    assert lines[site['before_optimizer']-1].strip()=='self.optimizer.step()'
    assert lines[site['before_backward']-1].strip()=='loss.backward()'
    assert freeze['work']['train_sample_slots']==300000*512*160
    assert freeze['work']['validation_sample_slots']==60*32*32*160


def test_batched_camera_prefix(freeze,record_property):
    import json
    import torch
    import torch.nn.functional as F

    root=Path(freeze['rgb_root'])
    split=freeze['splits']
    with np.load(root/'calibrations.npz',allow_pickle=False) as z:
        assert z['source_camera_ids'].tolist()==list(map(int,split['train']+split['validation']))
        poses=torch.from_numpy(z['pose'])
        intrinsics=torch.from_numpy(z['K'])
    official=g.check(source(freeze,'network/renderer.py'),freeze['official_inventory']['network/renderer.py'])
    cls=official_class(official,'NeROShapeRenderer',
        {'_construct_ray_batch','_process_ray_batch','near_far_from_sphere','get_human_coordinate_poses'},
        dict(torch=torch,F=F,np=np))
    witness=cls()
    witness.cfg={'fixed_camera':False}
    witness.train_ids=split['train']
    witness.train_poses=poses[:-1]
    witness.train_imgs_info=dict(imgs=torch.zeros(len(split['train']),3,128,128),
                                 poses=witness.train_poses,Ks=intrinsics[:-1])
    original=cls.get_human_coordinate_poses
    with pytest.raises(RuntimeError,match='single memory location'):
        original(witness,witness.train_poses)
    with training.bind_human_coordinates(cls) as reference:
        assert reference is original
        metrics=training.batched_camera_witness(witness,reference,torch,freeze['camera_witness'])
        assert torch.equal(witness.get_human_coordinate_poses(poses[-1:]),original(witness,poses[-1:]))
    assert cls.get_human_coordinate_poses is original
    assert metrics['camera_ids']==split['train'] and metrics['prefix_ray_rows']==1464
    assert metrics['device']=='cpu' and not metrics['matmul_allow_tf32']
    assert metrics['max_abs'].keys()==set(training.CAMERA_OUTPUTS)
    record_property('torch_cpu',torch.__version__)
    record_property('complete_camera_max_abs',json.dumps(metrics['max_abs'],sort_keys=True))


def test_legacy_concat_binding_is_scoped():
    operation=lambda items,dim: (items,dim)
    legacy=SimpleNamespace(cat=operation)
    with worker.official_concat_alias(legacy):
        assert legacy.concat is legacy.cat and legacy.concat([1,2],dim=-1)==([1,2],-1)
    assert not hasattr(legacy,'concat')
    modern=SimpleNamespace(cat=operation,concat=object())
    original=modern.concat
    with worker.official_concat_alias(modern):
        assert modern.concat is original


def test_load_gate_uses_the_owned_open_descriptor_once(tmp_path):
    allowed=tmp_path/'owned'
    other=tmp_path/'elsewhere'
    allowed.write_bytes(b'a')
    other.write_bytes(b'b')
    torch=SimpleNamespace(load=lambda descriptor,**kw:descriptor.read())
    r=dict(checkpoint_loads=0)
    with owned_checkpoint_read(torch,r),allowed.open('rb') as owned,other.open('rb') as foreign:
        with pytest.raises(SignatureError,match='Unauthorized'):
            torch.load(owned,map_location='cpu')
        r['checkpoint_window']=str(allowed)
        with pytest.raises(SignatureError,match='Unauthorized'):
            torch.load(foreign,map_location='cpu')
        assert torch.load(owned,map_location='cpu')==b'a'
        with pytest.raises(SignatureError,match='Unauthorized'):
            torch.load(owned,map_location='cpu')
    assert r['checkpoint_loads']==1


def test_exact_approval_rejects_another_output(freeze,tmp_path):
    commit='a'*40
    sha=g.digest(g.ROOT/g.FREEZE)
    expected=g.authorization(freeze,commit,sha)
    for label in ('correct','foreign'):
        path=tmp_path/f'{label}.json'
        g.write(path,expected if label=='correct' else dict(expected,output='/tmp/other-output'))
        args=SimpleNamespace(commit=commit,freeze_sha256=sha,authorization_sha256=g.digest(path))
        if label=='correct':
            g.approval(freeze,args,path)
        else:
            with pytest.raises(SignatureError,match='Exact Gate 29 approval'):
                g.approval(freeze,args,path)


def test_archive_support_comparison_without_replaying_renderers(freeze,tmp_path):
    paths={k:Path(v['root']) for k,v in freeze['comparators'].items()}
    # Use the same archived endpoint twice to exercise the candidate and comparator
    # dispatch. Only the numerical arrays are read.
    paths={'NeRO':paths['25-A'],**paths}
    rows={k:g.read(p/'evaluate/evaluation.json') for k,p in paths.items()}
    for k,p in paths.items():
        verification.supported_archive(freeze,p/'evaluate',rows[k],k!='Gate22')
    scored=verification.compare(freeze,paths,rows)
    same=scored['scores']['NeRO+25-A']
    assert same['NeRO']==same['25-A'] and scored['scores']['all_methods']
    assert len(scored['incidence'])==6
    assert verification.raster_metrics(freeze,tmp_path,rows)['NeRO'][
        'held_view_nvs']['matched_support']==scored['full_support']['NeRO']['valid']


def test_published_export_and_common_extractor_compile(freeze,tmp_path):
    from experiments.bell_nero_gate29_evaluate import official_summary
    from experiments import evaluate_bell_geometry_gate25 as controls
    expected=source(freeze,'extract_mesh.py').read_text()
    assert 'trimesh.Trimesh(vertices, triangles)' in expected
    assert 'default=512' in expected
    assert controls.capture_runner().__globals__['candidate'].__name__=='candidate'
    assert official_summary(np.eye(3),[[0,0,1],[0,1,2]])['zero_area_faces']==1
