"""One gated convention witness and the missing fitting-only full-model normals."""
from importlib.metadata import version
from pathlib import Path
import platform
from shutil import copyfile
import sys
import time

import numpy as np
from PIL import Image

from audits.bear_gate31 import SIZE
from benchmarks.bell_e11 import linear_to_srgb
from benchmarks.bell_nero_gate29 import check, item, read, write
from experiments import stablenormal_gate36 as g, stablenormal_gate36_v2 as v2
from experiments.bear_normal_gate37_train import RASTER
from infrastructure.signatures import require
from infrastructure.stage_sources import ROOT, digest

GATE36 = 'docs/results/publication_gate36/failed-evaluation-v2/execution-manifest.json'
GATE36_COMPLETE = 'docs/results/publication_gate36/complete-v2/evaluation-manifest.json'
CAT = 'docs/results/publication_gate18/reference-admission-v1/admission.json'
CAMERAS = (0,58)
WITNESS = dict(cameras=list(CAMERAS),signs=[-1,-1,-1],interior_margin_pixels=2,
               axis_min_abs=.5,minimum_points=50,minimum_sign_fraction=.65,maximum_view_median_deg=35.)
MAX_OUTPUT = 3*2**30
BEAR_CASES = 76
SEED = 6033


def check_image_layout(path):
    with Image.open(path) as image:
        require(image.size==SIZE[::-1],f'Unexpected Bear raster width or height: {path}')


def read_normal_export(path, identity):
    with np.load(check(path,identity),allow_pickle=False) as z:
        raw,valid = z['normal_model'],z['valid']
    require(raw.shape==(*SIZE,3) and raw.dtype==np.float32 and valid.shape==SIZE
            and valid.dtype==np.bool_ and np.isfinite(raw).all()
            and (raw[~valid]==0).all(),f'Unexpected Bear normal raster layout or contents: {path}')
    return raw,valid


def bind(f):
    """Freeze the authenticated image source and the reusable model-coordinate exports."""
    v = v2.plan(v2.digest(ROOT/v2.FREEZE))
    seal = read(ROOT/GATE36)
    completed = read(ROOT/GATE36_COMPLETE)
    require(seal['execution']==completed['original_inference'] and completed['exit_code']==0
            and seal['output']==v['output'] and completed['original_seal_preserved'],
            'Gate 36 completed evaluation does not bind the V2 prediction seal')
    require(tuple(v['bear']['size'])==SIZE,'Detached Gate 36 frozen Bear raster height or width')
    original = Path(v['output'])
    r = read(check(original/'predictions.json',seal['files']['predictions.json']))
    v2.check_replay(original,seal['execution'])
    reuse = {}
    archive = {a['camera']:a for a in v['bear']['views']}
    inventory = []
    acquisition = Path(f['acquisition_root'])
    for name,cam in f['split']['train']:
        relative = f'train/rgb/{name}'
        rgb = f['acquisition_files'][relative]
        mask_relative = f'train/mask/{Path(name).stem}.png'
        mask = f['acquisition_files'][mask_relative]
        check_image_layout(check(acquisition/relative,rgb))
        check_image_layout(check(acquisition/mask_relative,mask))
        entry = dict(camera=cam,filename=name,input=rgb,seed=SEED+cam)
        if cam in archive:
            row = r['records'][f'bear-{cam}-Photo']
            path = original/f'predictions/bear-{cam}-Photo.npz'
            require(archive[cam]['name']==name and archive[cam]['rgb']['Photo']['identity']==rgb
                    and archive[cam]['mask']['identity']==mask and row['input']==rgb and row['seed']==entry['seed']
                    and row['file']==seal['files'][str(path.relative_to(original))],
                    'Changed Gate 36 RGB, seed or normal identity')
            _,valid = read_normal_export(path,row['file'])
            require(int(valid.sum())==row['valid'] and valid.size==row['pixels'],
                    'Detached Gate 36 Bear validity receipt')
            reuse[str(cam)]=dict(path=str(path),file=row['file'])
        inventory.append(entry)
    require(len(inventory)==86 and len(reuse)==10,'Detached Gate 37 fitting-only inventory')

    admitted = read(ROOT/CAT)
    ref = Path(admitted['source_output'])/'reference'
    cat = read(check(ref/'receipt.json',admitted['reference_receipt']))
    names = ('calibration.npz',*(f'{k}-{c}.npz' for c in CAMERAS for k in ('rays','view')))
    files = {n:cat['outputs'][n] for n in names}
    for n,i in files.items():
        check(ref/n,i)
    return dict(archive=dict(inference=seal['execution'],seal=item(ROOT/GATE36),
                completion=item(ROOT/GATE36_COMPLETE),freeze=dict(path=v2.FREEZE,sha256=digest(ROOT/v2.FREEZE)),
                inference_settings=v['inference'],reused=reuse),
                cat=dict(root=str(ref),admission=item(ROOT/CAT),receipt=admitted['reference_receipt'],files=files),
                inventory=inventory,raster=RASTER)


def cat_input(f,cam):
    ref = Path(f['cat']['root'])
    files = f['cat']['files']
    with np.load(check(ref/'calibration.npz',files['calibration.npz']),allow_pickle=False) as cal:
        ix = int(np.flatnonzero(cal['camera']==cam).item())
        pose,k = g.proper_pose(cal['pose'][ix]),cal['K'][ix]
    with np.load(check(ref/f'rays-{cam}.npz',files[f'rays-{cam}.npz']),allow_pickle=False) as rays:
        hit = rays['hit'].reshape(128,128)
        normals = rays['normals'].reshape(128,128,3)
        o,d = g.rays(pose,k,128,128)
        require(max(np.max(abs(o-rays['origins'])),np.max(abs(d-rays['directions'])))<=2e-6,
                'Detached Cat convention-witness calibration')
    with np.load(check(ref/f'view-{cam}.npz',files[f'view-{cam}.npz']),allow_pickle=False) as z:
        require(np.array_equal(z['hit_mask'],hit) and np.array_equal(z['pixel_indices'],np.flatnonzero(hit)),
                'Detached Cat witness RGB support')
        linear = np.zeros((128,128,3),np.float64)
        linear[hit] = z['components'][1,:,0,2]
        require(np.isfinite(linear).all() and (linear>=0).all(),'Invalid saved Cat radiance')
    pixels = linear_to_srgb(linear)
    optical,_ = g.unit(normals @ pose[:,:3].T)
    return Image.fromarray(pixels,'RGB'),hit,optical,int(np.sum(np.any(linear>1.,axis=-1)))


def verified_cat_input(f,cam,binding):
    path = check(ROOT/binding['path'],binding['identity'])
    image,hit,optical,clipped = cat_input(f,cam)
    with Image.open(path) as frozen:
        require(frozen.format=='PNG' and frozen.mode=='RGB' and frozen.size==image.size
                and np.array_equal(np.asarray(frozen),np.asarray(image)),
                f'Detached Cat camera {cam} RGB bytes from the frozen encoding')
    return image,hit,optical,clipped


def inner_mask(mask, margin):
    padded = np.pad(mask,margin)
    h,w = mask.shape
    return np.logical_and.reduce([padded[y:y+h,x:x+w] for y in range(2*margin+1) for x in range(2*margin+1)])


def witness_gate(data):
    require(tuple(data)==CAMERAS,'Detached Cat convention camera inventory')
    rows,reference,prediction = {},[],[]
    for cam,(raw,valid,hit,optical) in data.items():
        use = inner_mask(hit,WITNESS['interior_margin_pixels'])
        n = int(use.sum())
        keep = use&valid
        want,got = optical[keep],-raw[keep]
        error = g.angle(want,got)
        summary = g.angles(error,n)
        rows[str(cam)] = dict(angles=summary,passed=bool(n>=WITNESS['minimum_points'] and int(keep.sum())==n
            and summary['median_p90_p95'][0]<=WITNESS['maximum_view_median_deg']))
        reference.append(want)
        prediction.append(got)
    want,got = np.concatenate(reference),np.concatenate(prediction)
    cohorts = {}
    for axis,sign in ((0,1),(0,-1),(1,1),(1,-1),(2,-1)):
        select = sign*want[:,axis]>=WITNESS['axis_min_abs']
        component = sign*got[select,axis]
        n = len(component)
        fraction = int((component>0).sum())/n if n else None
        cohorts[f'{axis}/{sign}'] = dict(count=n,agreement=fraction,passed=bool(
            n>=WITNESS['minimum_points'] and fraction>=WITNESS['minimum_sign_fraction']))
    return dict(settings=WITNESS,views=rows,axes=cohorts,passed=all(
        x['passed'] for x in [*rows.values(),*cohorts.values()]))


def pack(out,plan,rows,convention):
    require(plan['raster']==RASTER,'Detached Gate 37 packing raster')
    now = time.monotonic()
    dest = out/'training-targets'
    dest.mkdir()
    target = np.lib.format.open_memmap(dest/'targets.npy',mode='w+',dtype=np.float32,shape=(len(plan['inventory']),SIZE[0]*SIZE[1],4))
    for i,row in enumerate(plan['inventory']):
        camera = str(row['camera'])
        recorded = rows.get(camera)
        reused = plan['archive']['reused'].get(camera)
        require((recorded is None)!=(reused is None),'Ambiguous Gate 37 prediction identity')
        path,identity = ((out/f'predictions/bear-{camera}.npz',recorded['file']) if recorded else
                          (Path(reused['path']),reused['file']))
        raw,valid = read_normal_export(path,identity)
        target[i,:,:3] = raw.reshape(-1,3,order='C')
        target[i,:,3] = valid.ravel(order='C')
    target.flush()
    del target
    write(dest/'targets.json',dict(images=plan['inventory'],raster=RASTER,convention_passed=convention['passed'],
          convention=item(out/'convention.json'),packed=item(dest/'targets.npy'),packing_seconds=time.monotonic()-now))


def check_prediction_runtime(v):
    require(Path(sys.executable).absolute()==g.ASSETS/'venv/bin/python3'
            and platform.python_version()==v['resources']['python']
            and {k:version(k) for k in v['runtime']}==v['runtime'],'Detached StableNormal runtime')


def prediction_imports(v):
    """Check the Gate 36 predictor's import boundary before allocating a GPU."""
    from experiments.stablenormal_gate36_native import custom_class

    root = Path(v['assets'])
    sys.path[:0] = [str(root/'StableNormal'),str(root/'dinov2')]
    from dinov2.hub.backbones import dinov2_vitl14
    from stablenormal.pipeline_stablenormal import StableNormalPipeline
    from stablenormal.pipeline_yoso_normal import YOSONormalsPipeline
    from stablenormal.scheduler.heuristics_ddimsampler import HEURI_DDIMScheduler
    import regex
    import transformers

    full = root/'stable-normal-v0-1'
    normal_control = custom_class(full/'controlnet/controlnetvae.py','ControlNetVAEModel')
    dino_control = custom_class(full/'dino_controlnet/dino_controlnetvae.py','DINOControlNetVAEModel')
    return (StableNormalPipeline,YOSONormalsPipeline,HEURI_DDIMScheduler,dinov2_vitl14,
            normal_control,dino_control,transformers,regex)


def run(f,out,execution):
    import torch
    from experiments.stablenormal_gate36_native import predictor

    v = v2.plan(f['archive']['freeze']['sha256'])
    check_prediction_runtime(v)
    device=torch.device('cuda:0')
    require(torch.cuda.is_available(),'Frozen StableNormal device unavailable')
    (out/'predictions').mkdir()
    log = out/'inference-timings.jsonl'
    infer,loading = v2.measure(torch,device,log,'model-load',lambda:predictor(v,torch))
    witness,prep = {},{}
    calls = 0

    def forward(label,image,seed):
        nonlocal calls
        require(calls<BEAR_CASES+len(CAMERAS),'Gate 37 inference-call ceiling')
        calls+=1
        return v2.measure(torch,device,log,label,lambda:v2.run_image(infer,torch,device,image,seed,v['inference']))

    for cam in CAMERAS:
        start=time.monotonic()
        binding = f['cat_rgb'][str(cam)]
        image,hit,optical,clipped = verified_cat_input(f,cam,binding)
        saved = out/f'convention-cat-{cam}-rgb.png'
        copyfile(ROOT/binding['path'],saved)
        check(saved,binding['identity'])
        prep[str(cam)] = dict(seconds=time.monotonic()-start,clipped_highlight_pixels=clipped)
        (raw,valid),_ = forward(f'cat-{cam}',image,SEED+cam)
        np.savez_compressed(out/f'convention-cat-{cam}.npz',normal_model=raw,valid=valid)
        witness[cam]=(raw,valid,hit,optical)
    gate = witness_gate(witness)
    write(out/'convention.json',dict(gate,execution=execution,preprocessing=prep,
          artifacts={p.name:item(p) for p in sorted(out.glob('convention-cat-*'))}))
    require(gate['passed'],'Fixed full-model coordinate convention failed; no Bear inference follows')

    rows = {}
    for row in f['inventory']:
        cam = str(row['camera'])
        if cam in f['archive']['reused']:
            continue
        start = time.monotonic()
        rgb = dict(path=str(Path(f['acquisition_root'])/'train/rgb'/row['filename']),identity=row['input'])
        image = g.rgb_image(rgb)
        prep_seconds = time.monotonic()-start
        (raw,valid),timer = forward(f'bear-{cam}',image,row['seed'])
        dest = out/f'predictions/bear-{cam}.npz'
        np.savez_compressed(dest,normal_model=raw,valid=valid)
        rows[cam] = dict(row,**timer,file=item(dest),preprocess_seconds=prep_seconds,valid=int(valid.sum()))
    require(len(rows)==BEAR_CASES and calls==BEAR_CASES+len(CAMERAS),'Incomplete Gate 37 inference inventory')
    pack(out,f,rows,gate)
    require(sum(p.stat().st_size for p in out.rglob('*') if p.is_file())<=MAX_OUTPUT,'Gate 37 preprocessing storage exceeded')
    write(out/'target-seal.json',dict(execution=execution,convention=item(out/'convention.json'),
          model_load=loading,reused=f['archive']['reused'],generated=rows,calls=calls,
          target_manifest=item(out/'training-targets/targets.json')))
