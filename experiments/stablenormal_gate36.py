"""Bounded StableNormal prediction and signed fitting-view geometry evaluation."""
import argparse
from importlib.metadata import version
import os
import platform
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from audits.bell_calibration_e11 import rays
from benchmarks.bell_nero_gate29 import check, item, read, write
from infrastructure.signatures import require
from infrastructure.stage_sources import ROOT, digest

FREEZE = 'docs/protocols/STABLENORMAL_FEASIBILITY_GATE36_V1.freeze.json'
PROTOCOL = 'stablenormal-feasibility-gate36-v1'
BEAR_IDS = (4,12,21,36,40,44,60,68,81,94)
BELL_IDS = (0,13,28,42,54,66,82,94,109,123)
ASSETS = Path('/home/isavand/paper/evidence/stablenormal-gate36-assets-v1')
PROCESSING_EDGE = 768
SEED = 6033
STEPS = 10
MAX_PAIRS = 18
POINTS_PER_PAIR = 512
MAX_OUTPUT_BYTES = 2**30


def file(row):
    return check(Path(row['path']),row['identity'])


def plan(sha):
    p = ROOT/FREEZE
    require(digest(p)==sha,'Detached Gate 36 freeze')
    f = read(p)
    require(f['protocol']==PROTOCOL and f['assets']==str(ASSETS)
            and f['inference']==dict(seed=SEED,steps=STEPS,processing_edge=PROCESSING_EDGE,ensemble=1,dtype='float16',
                                    max_calls=31,replay=['Bell',0,'L0'])
            and f['work']==dict(bear_closest_rays=3*10*768*1024,mutual_visibility_rays=MAX_PAIRS*POINTS_PER_PAIR,
                               historical_checkpoint_reads=0,optimizer_updates=0,independent_rendering=0)
            and tuple(v['camera'] for v in f['bear']['views'])==BEAR_IDS
            and tuple(v['camera'] for v in f['bell']['views'])==BELL_IDS,'Detached Gate 36 work or camera identities')
    for name,i in f['sources'].items():
        check(ROOT/name,i)
    return f


def authorization(f,commit,sha):
    return dict(protocol=PROTOCOL,approved=True,commit=commit,freeze_sha256=sha,output=f['output'],
                inference=f['inference'],work=f['work'],resources=f['resources'],models=f['models'],
                data={'bear':list(BEAR_IDS),'bell':list(BELL_IDS),'bell_lighting':['L0','L1']},launches=1,retries=0)


def revision(path, expected):
    def git(*args):
        return subprocess.check_output(['git','-C',str(path),*args], text=True).strip()
    require(git('rev-parse','HEAD')==expected and not git('status','--porcelain','--untracked-files=all'),
            'Detached source revision: '+str(path))


def git_blob(path):
    import hashlib
    data = path.read_bytes()
    return hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()


def model_files(f):
    for key in ('StableNormal','dinov2'):
        revision(ASSETS/key,f['models']['source'][key])
    file(f['models']['dino'])
    for model,spec in f['models']['huggingface'].items():
        root = ASSETS/model
        require(root.is_dir() and not root.is_symlink(),'Missing staged model: '+model)
        for name,record in spec['files'].items():
            path = root/name
            if 'sha256' in record:
                check(path,record)
            else:
                require(path.is_file() and path.resolve()==path and path.stat().st_size==record['bytes']
                        and git_blob(path)==record['git_blob'],'Detached model config: '+str(path))
        require({p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}==set(spec['files']),
                'Unexpected staged model files')


def data_files(f):
    for row in f['admission']:
        file(row)
    for key in ('bear','bell'):
        scene = f[key]
        file(scene['calibration'])
        for v in scene['views']:
            for attr in ('rgb','mask','rays','labels','L1_linear_mask_witness'):
                if attr in v:
                    for rec in (v[attr].values() if attr=='rgb' else (v[attr],)):
                        file(rec)
        for row in scene['meshes'].values():
            file(row)


def rgb_image(row):
    with Image.open(file(row)) as im:
        require(im.mode in ('RGB','RGBA'),'Detached calibrated RGB raster')
        return im.convert('RGB')


def unit(normal):
    """Invalid and zero vectors have an explicit mask and a zero storage sentinel."""
    normal = np.asarray(normal,dtype=np.float64)
    require(normal.ndim>=1 and normal.shape[-1]==3,'Expected XYZ normal vectors')
    finite = np.isfinite(normal).all(axis=-1)
    vector = np.where(finite[...,None],normal,0.)
    length = np.linalg.norm(vector,axis=-1)
    valid = finite & np.isfinite(length) & (length>1e-6)
    scaled = vector/np.where(valid,length,1.)[...,None]
    return np.where(valid[...,None],scaled,0.).astype(np.float32),valid


def proper_pose(pose):
    p = np.asarray(pose,dtype=np.float64)
    require(p.shape==(3,4) and np.isfinite(p).all(),'Malformed world-to-camera pose')
    r = p[:,:3]
    require(np.max(np.abs(r@r.T-np.eye(3)))<=2e-6 and abs(np.linalg.det(r)-1.)<=2e-6,'Improper camera pose')
    return p


def model_to_world(normal,pose):
    """StableNormal left/up/toward to calibrated right/down/away, then camera to world."""
    return unit((-np.asarray(normal)) @ proper_pose(pose)[:,:3])


def project(points,pose,k):
    """Return continuous edge-origin pixels. Integer bin i centers at i+0.5."""
    p = proper_pose(pose)
    camera = np.asarray(points) @ p[:,:3].T+p[:,3]
    in_front = camera[:,2]>0.
    xy = (camera@np.asarray(k).T)[:,:2]/np.where(in_front,camera[:,2],1.)[:,None]
    return xy,in_front


def bilinear(field,valid,xy):
    """Never interpolate across an invalid corner or outside the raster."""
    h,w = valid.shape
    ij = xy-.5
    a = np.floor(ij).astype(np.int64)
    ratio = ij-a
    x,y = a.T
    inside = (x>=0)&(y>=0)&(x+1<w)&(y+1<h)
    x,y = np.clip(x,0,w-2),np.clip(y,0,h-2)
    corners = ((0,0),(1,0),(0,1),(1,1))
    use = inside & np.logical_and.reduce([valid[y+dy,x+dx] for dx,dy in corners])
    u,v = ratio.T
    estimates = sum(weight[:,None]*field[y+dy,x+dx] for (dx,dy),weight in
                    zip(corners,((1-u)*(1-v),u*(1-v),(1-u)*v,u*v)))
    n,ok = unit(estimates)
    return n,use&ok


def angle(a,b):
    a,b = np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    denominator = np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    require((denominator>0.).all(),'Invalid vectors entered signed-angle scoring')
    cosine = np.einsum('...i,...i->...',a,b)/denominator
    return np.degrees(np.arccos(np.clip(cosine,-1.,1.)))


def angles(x, denominator):
    return dict(count=len(x),denominator=int(denominator),coverage=len(x)/max(1,int(denominator)),
                median_p90_p95=np.quantile(x,[.5,.9,.95]).tolist() if len(x) else None,
                over_45=int((x>45).sum()),opposed=int((x>90).sum()))


def keys(f):
    for scene in ('bear','bell'):
        for v in f[scene]['views']:
            for light in v['rgb']:
                yield f"{scene}-{v['camera']}-{light}", v, light


def predict(f,out):
    from experiments.stablenormal_gate36_native import predictor
    import resource
    import time
    import torch

    path = out/'predictions'
    path.mkdir()
    infer = predictor(f,torch)
    records = {}
    def run(v,light):
        im = rgb_image(v['rgb'][light])
        generator = torch.Generator(device='cuda:0').manual_seed(SEED+int(v['camera']))
        start = time.monotonic()
        p = infer(im,processing_resolution=PROCESSING_EDGE,num_inference_steps=STEPS,ensemble_size=1,batch_size=1,
                  match_input_resolution=True,generator=generator,output_type='np').prediction
        torch.cuda.synchronize()
        require(p.shape==(1,im.height,im.width,3),'Foreign StableNormal output footprint')
        n,good = unit(p[0])
        return n,good,time.monotonic()-start
    for key,v,light in keys(f):
        n,valid,seconds = run(v,light)
        dest = path/f'{key}.npz'
        np.savez_compressed(dest,normal_model=n,valid=valid)
        output_cap(out)
        records[key] = dict(file=item(dest), valid=int(valid.sum()),pixels=int(valid.size),seconds=seconds,seed=SEED+v['camera'])
    v = f['bell']['views'][0]
    n,valid,seconds = run(v,'L0')
    with np.load(path/'bell-0-L0.npz',allow_pickle=False) as z:
        require(np.array_equal(n,z['normal_model']) and np.array_equal(valid,z['valid']),'Same-seed numeric replay differs')
    require(len(records)+1==f['inference']['max_calls'],'Detached inference count')
    write(out/'predictions.json',dict(records=records,replay_exact=True,replay_seconds=seconds,
          calls=len(records)+1,cuda_peak_allocated=int(torch.cuda.max_memory_allocated()),
          cuda_peak_reserved=int(torch.cuda.max_memory_reserved()),max_RSS_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024))


def output_cap(out):
    require(sum(p.stat().st_size for p in out.rglob('*') if p.is_file())<=MAX_OUTPUT_BYTES,'Gate 36 output budget exceeded')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','predict','evaluate'))
    parser.add_argument('--commit',required=True)
    parser.add_argument('--freeze-sha256',required=True)
    parser.add_argument('--authorization',required=True,type=Path)
    args = parser.parse_args()
    f = plan(args.freeze_sha256)
    revision(ROOT,args.commit)
    require(read(args.authorization)==authorization(f,args.commit,args.freeze_sha256),'Exact separate Gate 36 approval required')
    require(Path(sys.executable).absolute()==ASSETS/'venv/bin/python3'
            and platform.python_version()==f['resources']['python']
            and {k:version(k) for k in f['runtime']}==f['runtime'],'Detached isolated runtime')
    out = Path(f['output'])
    if args.phase=='preflight':
        require(not os.path.lexists(out),'Gate 36 output already consumed')
        data_files(f)
        model_files(f)
        print(out)
        return
    check(out/'freeze.json',item(ROOT/FREEZE))
    if args.phase=='predict':
        model_files(f)
        predict(f,out)
    else:
        from experiments.analyze_stablenormal_gate36 import evaluate
        data_files(f)
        evaluate(f,out)
    output_cap(out)


if __name__=='__main__':
    main()
