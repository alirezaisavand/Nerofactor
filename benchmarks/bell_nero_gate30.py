"""Frozen official NeRO Stage II inputs and ownership rules."""
import os
import json
from hashlib import sha256
from pathlib import Path
from shutil import copyfile, disk_usage

from benchmarks import bell_nero_gate29 as parent
from infrastructure.stage_sources import ROOT, digest
from infrastructure.signatures import require

PROTOCOL = 'bell-official-nero-stage2-gate30-v1'
FREEZE = 'docs/protocols/BELL_OFFICIAL_NERO_STAGE2_GATE30_V1.freeze.json'
CONFIG = 'configs/material/syn/bell.yaml'
ENDPOINTS = (10000, 100000)
STEPS = 100000
ROLES = ('learned_direct','L1','third')
PHASES = ('train','held-10000','held-100000','verify')
TRAIN_PACKET = 'training-packet.json'
TRAIN_FIELDS = ('protocol','upstream_commit','upstream_tree','image','seed','output','rgb_manifest','work','resources','splits',
                'training_code','mounted_official','rgb_files','calibration_subset_sha256','backend',
                'jit_cache','jit_cache_mtime_ns','camera_pixels')
check, item, read, write = parent.check, parent.item, parent.read, parent.write


def training_plan(root,sha):
    f=read(root/TRAIN_PACKET)
    require(f==training_packet(f,sha),'Unexpected immutable training packet')
    files=f['training_code']
    require({p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}==set(files)|{TRAIN_PACKET}
            and not any(p.is_symlink() for p in root.rglob('*')),'Unexpected files in isolated training code')
    for name,identity in files.items():
        check(root/name,identity)
    return f


def plan(sha):
    if ROOT==Path('/worker'):
        f=training_plan(ROOT,sha)
    else:
        require(digest(ROOT/FREEZE)==sha,'Gate 30 freeze digest differs')
        f=read(ROOT/FREEZE)
        for name,identity in f['project_files'].items():
            check(ROOT/name,identity)
    require(f['protocol']==PROTOCOL and f['upstream_commit']==parent.PIN,'Foreign Stage II definition')
    return f

def training_packet(f,sha):
    mesh={k:f['mesh'][k] for k in ('selected','vertices','selected_faces','native_arrays_sha256')}
    return dict({k:f[k] for k in TRAIN_FIELDS},mesh=mesh,parent_freeze_sha256=sha)


def authorization(f,commit,sha):
    packet=training_packet(f,sha)
    return dict(approved=True,protocol=PROTOCOL,commit=commit,freeze_sha256=sha,upstream_commit=f['upstream_commit'],
                upstream_tree=f['upstream_tree'],image=f['image'],output=f['output'],mesh=f['mesh']['selected'],
                rgb_manifest_sha256=f['rgb_manifest']['sha256'],seed=f['seed'],updates=STEPS,
                phases=list(PHASES),launches=1,retries=0,owned_cpu_checkpoint_steps=[1000,*ENDPOINTS],
                historical_checkpoint_loads=0,reference_integrations=0,work=f['work'],resources=f['resources'],
                training_packet_sha256=sha256(json.dumps(packet,sort_keys=True,separators=(',',':')).encode()).hexdigest())


def approval(f,args,path):
    require(path==path.resolve() and digest(path)==args.authorization_sha256 and
            read(path)==authorization(f,args.commit,args.freeze_sha256),'Exact Gate 30 execution approval required')


def context(f,args):
    return dict(protocol=PROTOCOL,phase=args.phase,commit=args.commit,freeze_sha256=args.freeze_sha256,
                authorization_sha256=args.authorization_sha256,image=f['image'],mesh=f['mesh']['selected'])


def derive_mesh(source,target):
    """Remove only triangles with exactly zero cross product at runtime coordinates."""
    import numpy as np
    from benchmarks.bell_geometry_e11 import mesh_arrays
    from benchmarks.bell_geometry_gate101 import write_ply
    vertices,faces=mesh_arrays(source)
    corners=vertices[faces].astype(np.float64)
    zero=np.all(np.cross(corners[:,1]-corners[:,0],corners[:,2]-corners[:,0])==0,axis=1)
    ids=np.flatnonzero(zero).tolist()
    require(len(ids)==10,'Official-mesh exact-zero face count changed')
    write_ply(target,vertices,faces[~zero])
    v,t=mesh_arrays(target)
    require(np.array_equal(v,vertices) and np.array_equal(t,faces[~zero]),'Mesh byte-order or coordinate adaptation changed')
    return dict(selected=item(target),removed_face_rows=ids,vertices=len(v),source_faces=len(faces),selected_faces=len(t))


def preflight(f):
    from subprocess import check_output
    out=Path(f['output'])
    require(not os.path.lexists(out) and disk_usage(out.parent).free>=f['resources']['required_free_bytes'],
            'Fresh output or storage unavailable')
    upstream=Path(f['official_root'])
    require(check_output(['git','-C',str(upstream),'rev-parse','HEAD','HEAD^{tree}'],text=True).split()
            ==[f['upstream_commit'],f['upstream_tree']] and
            not check_output(['git','-C',str(upstream),'status','--porcelain']),'Official source is not the frozen clean tree')
    for root,files in ((upstream,f['mounted_official']),(Path(f['rgb_root']),f['rgb_files']),
                       (Path(f['jit_cache_root']),f['jit_cache']),
                       *((Path(group['root']),group['files']) for group in f['evaluation_inputs'].values())):
        for name,identity in files.items():
            check(root/name,identity)
    require(set(f['rgb_files'])=={'calibrations.npz',*(f'bell/{c}.png' for c in f['splits']['train']+['58'])},
            'Foreign training RGB inventory')
    for name,row in f['mesh']['sources'].items():
        check(Path(row['path']),row['identity'])


def stage(f,out):
    """Stage the two isolated code mounts and the predetermined mesh."""
    for folder,source,files in (('official',Path(f['official_root']),f['mounted_official']),
                                ('worker',ROOT,f['training_code'])):
        dest=out/folder
        dest.mkdir()
        for name,identity in files.items():
            p=dest/name
            p.parent.mkdir(parents=True,exist_ok=True)
            copyfile(check(source/name,identity),p)
            check(p,identity)
    expected=digest(ROOT/FREEZE)
    check(out/'freeze.json',item(ROOT/FREEZE))
    write(out/'worker'/TRAIN_PACKET,training_packet(f,expected))
    source=f['mesh']['sources']['official']
    mesh=derive_mesh(check(Path(source['path']),source['identity']),out/'stage2-mesh.ply')
    require(all(f['mesh'][k]==v for k,v in mesh.items()),'Derived official mesh differs from freeze')
    write(out/'mesh-derivation.json',mesh)
