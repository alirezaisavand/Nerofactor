"""Run the hash-bound Gate 31 segmentation batch, or score sealed outputs on CPU."""
import argparse
import hashlib
import importlib.metadata
from pathlib import Path
import os
import resource
import shutil
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from tools.multiview_segmentation import Budget, SAM21, dump, load, read_mask, require, run_case, score

ROOT=Path(__file__).resolve().parents[1]
FREEZE=ROOT/'docs/protocols/MULTIVIEW_SEGMENTATION_GATE31_V1.freeze.json'
PROTOCOL='multiview-segmentation-gate31-v1'


def record(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    return dict(bytes=Path(path).stat().st_size,sha256=h.hexdigest())


def checked(path,identity):
    p=Path(path)
    require(p.is_file() and p.resolve()==p and record(p)==identity,'Mismatched frozen input '+str(p))
    return p


def plan():
    f=load(FREEZE)
    require(f['protocol']==PROTOCOL,'Mismatched segmentation freeze')
    for name,item in f['source_files'].items():
        checked(ROOT/name,item)
    return f


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def authorization(f,commit,sha):
    return dict(approved=True,protocol=PROTOCOL,commit=commit,freeze_sha256=sha,
                output=f['output'],checkpoint=f['model']['weights'],sources=f['model']['commit'],
                work=f['work'],resources=f['resources'],runs=1,retries=0,
                other_checkpoints=0,reconstruction_updates=0)


def preflight(f,args):
    require(git('rev-parse','HEAD')==args.commit and not git('status','--porcelain'),
            'Clean exact authorized source is required')
    sha=record(FREEZE)['sha256']
    require(args.freeze_sha256==sha and load(args.authorization)==authorization(f,args.commit,sha),
            'Exact explicit segmentation authorization required')
    require(Path(sys.executable).resolve()==Path(f['runtime']['python']).resolve()
            and all(importlib.metadata.version(n)==v for n,v in f['runtime']['packages'].items()),
            'Segmentation interpreter or dependency mismatch')
    model=Path(f['model']['root'])
    pin=subprocess.check_output(['git','-C',str(model),'rev-parse','HEAD'],text=True).strip()
    require(pin==f['model']['commit'],'SAM 2.1 source pin differs')
    for name,item in f['model']['files'].items():
        checked(model/name,item)
    base=Path(f['input_root'])
    found={p.relative_to(base).as_posix() for p in base.rglob('*') if p.is_file()}
    require(found==set(f['model_inputs']) and not any(p.is_symlink() for p in base.rglob('*')),
            'Fitting model input mount must contain only frozen case descriptions and RGB')
    for n,item in f['model_inputs'].items():
        checked(base/n,item)
    o=Path(f['output'])
    require(not os.path.lexists(o) and shutil.disk_usage(o.parent).free>=f['resources']['output_bytes'],
            'Fresh output and free space required')
    return model,base,o


def infer(f,args):
    model_root,base,out=preflight(f,args)
    affinity=sorted(os.sched_getaffinity(0))
    require(len(affinity)>=f['resources']['cpu_threads'],'Insufficient CPU affinity')
    os.sched_setaffinity(0,affinity[:f['resources']['cpu_threads']])
    import torch
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and torch.cuda.device_count()==1
            and 'A100' in torch.cuda.get_device_name(0),'Frozen single A100 device unavailable')
    sys.path.insert(0,str(model_root))
    torch.set_num_threads(f['resources']['cpu_threads'])
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(f['resources']['cuda_allocator_fraction'])
    torch.manual_seed(6033);torch.cuda.manual_seed_all(6033)
    out.mkdir()
    shutil.copyfile(FREEZE,out/'freeze.json')
    shutil.copyfile(args.authorization,out/'authorization.json')
    began=time.monotonic()
    c=Budget(f['work'])
    cases={}
    status='partial'
    peak=peak_reserved=0
    try:
        import sam2
        require(Path(sam2.__file__).resolve().parent==model_root/'sam2','Unexpected imported SAM source')
        model=SAM21(model_root/f['model']['checkpoint'],'cuda:0',c)
        peak=torch.cuda.max_memory_allocated()
        peak_reserved=torch.cuda.max_memory_reserved()
        for case,prompts in f['cases'].items():
            t=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            before=c.seconds.copy()
            spec=load(base/case/'case.json')
            click=load(checked(ROOT/prompts['path'],prompts['file']))
            require(not spec.get('corrections') and all('mask' not in p and p['provenance']=='image-only'
                                                     for p in click.values()),'Foreign prompt in the frozen case')
            run_case(spec,base/case/'rgb',click,out/case,model,c)
            size=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
            require(size<=f['resources']['output_bytes'] and
                    1024*resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=f['resources']['host_rss_bytes'],
                    'Segmentation output or host RSS cap')
            allocated=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
            peak=max(peak,allocated)
            peak_reserved=max(peak_reserved,reserved)
            cases[case]=dict(seconds=time.monotonic()-t,receipt=record(out/case/'receipt.json'),
                             model_seconds=dict(c.seconds-before),peak_cuda_bytes=allocated,
                             peak_cuda_reserved_bytes=reserved)
        require(dict(c.counts)==f['work'],'Frozen segmentation execution inventory changed')
        torch.cuda.synchronize()
        status='complete'
    finally:
        dump(out/'run.json',dict(status=status,work=dict(c.counts),cases=cases,elapsed_seconds=time.monotonic()-began,
             peak_cuda_bytes=max(peak,torch.cuda.max_memory_allocated()),
             peak_cuda_reserved_bytes=max(peak_reserved,torch.cuda.max_memory_reserved()),
             peak_host_RSS_bytes=1024*resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             device=torch.cuda.get_device_name(0),commit=args.commit,freeze_sha256=args.freeze_sha256,
             files={p.relative_to(out).as_posix():record(p) for p in sorted(out.rglob('*')) if p.is_file()}))


def shape_features(x):
    y,xs=np.nonzero(x)
    return np.array([len(y)/x.size,xs.mean()/x.shape[1] if len(y) else 0.,y.mean()/x.shape[0] if len(y) else 0.])


def track_agreement(masks,groups,tracks):
    """Held out from inference. Cross-view agreement on SfM observations only."""
    agree=pairs=0
    diagnostic={}
    for block in groups:
        for a,b in zip(block[:-1],block[1:]):
            n=good=0
            for t in tracks:
                if a not in t or b not in t or a not in masks or b not in masks:
                    continue
                xa,ya=t[a];xb,yb=t[b]
                n+=1;good+=bool(masks[a][ya,xa]==masks[b][yb,xb])
            pairs+=n;agree+=good
            diagnostic[f'{a}/{b}']=dict(pairs=n,agree=good)
    return dict(pairs=pairs,agreement=agree/pairs if pairs else None,edges=diagnostic)


def score_batch(f,output,references,annotations,dest):
    from scipy.ndimage import label
    inputs=Path(f['input_root'])
    got=load(output/'run.json')
    require(got['status']=='complete' and got['work']==f['work']
            and got['freeze_sha256']==record(FREEZE)['sha256'],'Incomplete native segmentation evidence')
    expected=authorization(f,got['commit'],got['freeze_sha256'])
    require(load(output/'authorization.json')==expected
            and record(output/'freeze.json')==record(FREEZE),'Detached execution identity')
    for n,r in got['files'].items():
        checked(output/n,r)
    annotation=load(checked(ROOT/f['annotation_panel']['path'],f['annotation_panel']['file']))
    frozen_refs=load(checked(references,f['scoring_inventory']))
    refroot=references.parent
    rows={}
    for case in f['cases']:
        spec=load(inputs/case/'case.json')
        view_ids=[x['id'] for x in spec['frames']]
        blocks=[[view_ids[i] for i in b] for b in spec['groups']]
        receipt=load(output/case/'receipt.json')
        truth={}
        for k,r in frozen_refs[case]['truth'].items():
            truth[k]=read_mask(checked(refroot/kpath(case,'truth',k),r))
        if case=='Bear' and annotations is not None:
            allowed={str(q['id']) for q in annotation['rows']}
            require({p.stem for p in annotations.glob('*.png')}==allowed,'Provide the exact full independent Bear panel')
            for k in allowed:
                truth[k]=read_mask(annotations/f'{k}.png')
        methods={}
        for method in ('independent','propagated','consensus',*frozen_refs[case]['historical']):
            mask={}
            result={}
            for k in view_ids:
                if method in frozen_refs[case]['historical']:
                    files=frozen_refs[case]['historical'][method]
                    if k not in files:continue
                    path=checked(refroot/kpath(case,method,k),files[k])
                else:
                    path=output/case/k/f'{method}.png'
                mask[k]=read_mask(path)
                # A singleton has both directions equal to a prompted still.
                singleton=any(len(b)==1 and k in b for b in blocks)
                result[k]=dict(components=int(label(mask[k],structure=np.ones((3,3),bool))[1]),
                               scope='single-frame reset' if singleton else 'multiview block',
                               prompted=receipt['views'][k]['prompted'],**(score(mask[k],truth[k]) if k in truth else {}))
            consistency=[]
            for block in blocks:
                for a,b in zip(block[:-1],block[1:]):
                    if a in mask and b in mask:
                        change=shape_features(mask[b])-shape_features(mask[a])
                        z=dict(a=a,b=b,foreground_area_centroid_delta=change.tolist())
                        if a in truth and b in truth:
                            delta=shape_features(truth[b])-shape_features(truth[a])
                            z['delta_error']=(change-delta).tolist()
                        consistency.append(z)
            eligible=[x for x in result.values() if 'IoU' in x]
            metrics=('IoU','precision','recall','boundary_F')
            avg={k:float(np.mean([x[k] for x in eligible])) for k in metrics} if eligible else None
            failures=[k for k,x in result.items() if 'IoU' in x and
                      (x['IoU']<.90 or x['precision']<.95 or x['recall']<.95 or x['boundary_F']<.90)]
            strata={}
            for label_,subset in [('unprompted',[x for x in eligible if not x['prompted']]),
                                  ('prompted',[x for x in eligible if x['prompted']]),
                                  ('multiview',[x for x in eligible if x['scope']=='multiview block'])]:
                strata[label_]=dict(views=len(subset),mean={k:float(np.mean([x[k] for x in subset]))
                                                          for k in metrics} if subset else None)
            methods[method]=dict(per_view=result,mean=avg,scored=len(eligible),strata=strata,
                                 prospective_mask_floor_failures=failures,adjacent_changes=consistency)
            if case=='Bear' and frozen_refs[case].get('tracks'):
                tr=load(checked(refroot/'bear-tracks.json',frozen_refs[case]['tracks']))
                methods[method]['SfM_same_track_label_agreement']=track_agreement(mask,blocks,tr['tracks'])
        rows[case]=dict(methods=methods,scoring_reference=frozen_refs[case]['reference_scope'],
                        raw_drift_witnesses=receipt['views'],prompted=receipt['prompted'],corrected=receipt['corrected'])
    dump(dest,dict(cases=rows,runtime=got['elapsed_seconds'],case_runtime=got['cases'],
                   peak_cuda_bytes=got['peak_cuda_bytes'],
                   peak_cuda_reserved_bytes=got['peak_cuda_reserved_bytes'],scoring_inventory=record(references),
                   bear_independent_annotations=({str(p.name):record(p) for p in sorted(annotations.glob('*.png'))}
                                                 if annotations else {}),
                   bear_status='independent review required' if annotations else 'awaiting independent annotations'))


def kpath(scene,method,frame):
    return Path(scene)/method/(frame+'.png')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='phase',required=True)
    for phase in ('preflight','infer'):
        run=sub.add_parser(phase)
        run.add_argument('--commit',required=True)
        run.add_argument('--freeze-sha256',required=True)
        run.add_argument('--authorization',required=True,type=Path)
    scoring=sub.add_parser('score')
    scoring.add_argument('--annotations',type=Path)
    scoring.add_argument('--destination',required=True,type=Path)
    args=p.parse_args()
    f=plan()
    if args.phase=='infer':
        infer(f,args)
    elif args.phase=='preflight':
        preflight(f,args)
        print(f['output'])
    else:
        score_batch(f,Path(f['output']),Path(f['scoring_inventory_path']),args.annotations,args.destination)


if __name__=='__main__':
    main()
