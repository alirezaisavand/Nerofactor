"""Exact authorization, staging and evidence identities for one official NeRO run."""
import json
import os
from pathlib import Path
from shutil import copyfile, disk_usage

from infrastructure.signatures import require
from infrastructure.stage_sources import ROOT, digest

PROTOCOL = 'bell-official-nero-stage1-gate29-v3'
PIN = '89166a96ea81141dfeec5ba0fc541ccaec92aae4'
FREEZE = 'docs/protocols/BELL_OFFICIAL_NERO_STAGE1_GATE29_V3.freeze.json'
CONFIG = 'configs/shape/syn/bell.yaml'
STEP = 300000
KEEP = (1000, 15000, 30000, 50000)
CODE_MOUNT = Path('/inputs/official')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def item(path):
    return dict(bytes=path.stat().st_size, sha256=digest(path))


def check(path, expected):
    require(path.is_file() and path.resolve()==path and item(path)==expected,'Detached Gate 29 file '+str(path))
    return path


def plan(expected):
    require(digest(ROOT/FREEZE)==expected,'Gate 29 freeze mismatch')
    f=read(ROOT/FREEZE)
    require(f['protocol']==PROTOCOL and f['upstream_commit']==PIN and f['work']['updates']==STEP,
            'Unexpected Gate 29 protocol')
    if ROOT==Path('/worker'):
        files=f['training_code']
        found={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()}
        require(found==set(files)|{FREEZE,'training-worker'} and
                not any(p.is_symlink() for p in ROOT.rglob('*')),'Unexpected restricted training code root')
    else:
        files=f['project_files']
    for name,identity in files.items():
        check(ROOT/name,identity)
    return f


def authorization(f, commit, freeze):
    return dict(approved=True,protocol=PROTOCOL,commit=commit,freeze_sha256=freeze,
                upstream_commit=PIN,upstream_tree=f['upstream_tree'],image=f['image'],seed=f['seed'],
                output=f['output'],rgb_manifest_sha256=f['rgb_manifest']['sha256'],launches=1,retries=0,
                ordered_phases=['train','evaluate','verify'],owned_cpu_checkpoint_steps=[1000,STEP],
                historical_checkpoint_loads=0,material_updates=0,work=f['work'],resources=f['resources'],
                camera_witness=f['camera_witness'])


def approval(f,args,path):
    require(path.resolve()==path and digest(path)==args.authorization_sha256 and
            read(path)==authorization(f,args.commit,args.freeze_sha256),'Exact Gate 29 approval required')


def context(f,args,phase):
    return dict(protocol=PROTOCOL,phase=phase,commit=args.commit,freeze_sha256=args.freeze_sha256,
                authorization_sha256=args.authorization_sha256,upstream_commit=PIN,upstream_tree=f['upstream_tree'],
                image=f['image'],seed=f['seed'],splits=f['splits'])


def preflight(f):
    from subprocess import check_output
    root=Path(f['output'])
    require(not os.path.lexists(root) and disk_usage(root.parent).free>f['resources']['batch_free_bytes'],
            'Fresh Gate 29 output and sufficient space required')
    official=Path(f['official_root'])
    require(check_output(['git','-C',str(official),'rev-parse','HEAD','HEAD^{tree}'],text=True).split()
            ==[PIN,f['upstream_tree']] and
            not check_output(['git','-C',str(official),'status','--porcelain']),
            'Upstream checkout is dirty or detached from its pin')
    for root_path,files in ((f['official_root'],f['official_inventory']),
                            (f['rgb_root'],f['rgb_files']),
                            (f['oracle_root'],f['eval_files']),
                            (f['jit_cache_root'],f['jit_cache']),
                            (f['reference_root'],f['reference_files']),
                            (f['gate23_held'],f['gate23_files']),
                            (f['gate22_root'],f['gate22_files'])):
        for name,identity in files.items():
            check(Path(root_path)/name,identity)
    for dependency in f['dependencies'].values():
        if dependency['local_form']=='git':
            require(check_output(['git','-C',dependency['root'],'rev-parse','HEAD','HEAD^{tree}'],text=True).split()
                    ==[dependency['commit'],dependency['tree']],'Detached official dependency source')
        else:
            require(dependency['local_form']=='file export','Unexpected dependency provenance')
        for name,identity in dependency['files'].items():
            check(Path(dependency['root'])/name,identity)
    for archive in f['comparators'].values():
        check(Path(archive['root'])/'evaluate/evaluation.json',archive['receipt'])
        check(Path(archive['root'])/archive['verification_path'],archive['verification'])
    check(Path(f['outside_mask_path']),f['outside_mask'])


def stage_sources(f,root):
    """Provide immutable program files plus the official LUT, excluding other assets."""
    for folder,source,files in (('official',Path(f['official_root']),f['mounted_official']),
                                ('worker',ROOT,f['training_code'])):
        dest=root/folder
        dest.mkdir()
        for name,identity in files.items():
            path=dest/name
            path.parent.mkdir(parents=True,exist_ok=True)
            copyfile(check(source/name,identity),path)
            check(path,identity)
    worker_freeze=root/'worker'/FREEZE
    worker_freeze.parent.mkdir(parents=True,exist_ok=True)
    copyfile(check(ROOT/FREEZE,item(root/'freeze.json')),worker_freeze)
    (root/'worker'/'training-worker').touch(exist_ok=False)


def shipped_official(f, root=CODE_MOUNT):
    require(set(f['mounted_official'])=={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
            and not any(p.is_symlink() for p in root.rglob('*')), 'Foreign files in official native mount')
    for name,id in f['mounted_official'].items():
        check(root/name,id)


def manifest(root, receipt):
    return {p.relative_to(root).as_posix():item(p) for p in sorted(root.rglob('*'))
            if p.is_file() and not p.is_symlink() and p not in (receipt,receipt.with_suffix('.next'))}


def completed_training(f,args,root):
    path=root/'training.json'
    a=read(path)
    c=context(f,args,'train')
    require(all(a.get(k)==v for k,v in c.items()) and a['status']=='complete' and a['cleanup_verified']
            and not a['cleanup_errors'] and a['adam_returns']==STEP and a['validation_calls']==60
            and a['periodic_saves']==300 and a['checkpoint_loads']==1 and
            a['lifecycle_1000']['native_validation_calls']==0 and
            a['lifecycle_1000']['optimizer_and_weights_replayed'] and len(a['lifecycle_1000']['workers'])==8
            and len(a['validation_workers'])==8 and a['last_validation']['step']==STEP
            and a['last_validation']['camera']=='58'
            and a['ray_counts']=={k:f['work'][k+'_rays'] for k in ('train','validation')}
            and a['final_slots']=={k:f['work'][k+'_sample_slots'] for k in ('train','validation')},
            'Incomplete official training receipt')
    require(a['endpoint_relative']=='workspace/data/model/bell_shape/model.pth'
            and a['effective_losses']==['nerf_render','eikonal','std','init_sdf_reg','occ']
            and a['data_access']=={role:{key:n for key in ('rgb','K','pose')}
                                   for role,n in (('train',122),('validation',1))}
            and a['FG_texture_witness']['points']==3 and a['FG_texture_witness']['maximum_texel_error']<=2e-6
            and [x['parameters_changed'] for x in a['witnesses'][:2]]==[False,True]
            and set(a['kept'])==set(map(str,KEEP)), 'NeRO initial/runtime/checkpoint witness differs')
    camera=a['batched_camera_witness']
    policy=f['camera_witness']
    limits=policy['tf32_max_abs'] if camera['matmul_allow_tf32'] else policy['fp32_max_abs']
    require(a['official_torch_concat_alias'] is True and camera['device']=='cuda:0' and
            camera['matmul_allow_tf32']==a['runtime']['matmul_allow_tf32'] and
            camera['camera_ids']==f['splits']['train'] and camera['pixels']==policy['pixels'] and
            all(camera[k]==policy[k] for k in ('constructed_ray_rows','batched_calls','single_pose_calls','prefix_ray_rows'))
            and camera['max_abs'].keys()==limits.keys() and all(0<=camera['max_abs'][k]<=limit for k,limit in limits.items()),
            'Detached native complete-batch camera witness')
    check(root/a['endpoint_relative'],a['endpoint_checkpoint'])
    require(a['kept']['1000']==a['lifecycle_1000']['checkpoint'],'Detached 1k checkpoint receipt')
    for step,identity in a['kept'].items():
        check(root/f'model-step{step}.pth',identity)
    for name,identity in a['artifacts'].items():
        check(root/name,identity)
    return a
