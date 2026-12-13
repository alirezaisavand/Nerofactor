"""Gate 36 V2. Isolate each prediction's RNG and require a saved replay up front."""
import argparse
from contextlib import contextmanager
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.bell_nero_gate29 import check, item, read, write
from experiments import stablenormal_gate36 as v1
from infrastructure.signatures import require
from infrastructure.stage_sources import ROOT, digest

FREEZE = 'docs/protocols/STABLENORMAL_FEASIBILITY_GATE36_V2.freeze.json'
PROTOCOL = 'stablenormal-feasibility-gate36-v2'
V1_SHA = '4b99167606bb04b28cef76a3ef748992b454b87ad6f63293c0bcc4dd37b49959'
REPLAY_CASE = 'bell-0-L0'
RNG_POLICY = 'forked-cpu-and-selected-cuda-defaults-plus-explicit-cuda-generator'


def plan(sha):
    path = ROOT/FREEZE
    require(digest(path)==sha, 'Detached Gate 36 V2 freeze')
    f, base = read(path), v1.plan(V1_SHA)
    changed = {'protocol','output','inference','sources'}
    require(set(f)==(set(base)|{'parent_freeze'})
            and all(f[k]==v for k,v in base.items() if k not in changed)
            and f['parent_freeze']==dict(path=v1.FREEZE,sha256=V1_SHA)
            and f['protocol']==PROTOCOL and f['output']!=base['output']
            and f['inference']==dict(base['inference'],rng_policy=RNG_POLICY,replay_first=True),
            'Changed Gate 36 V1 science or work envelope')
    for name,identity in f['sources'].items():
        check(ROOT/name,identity)
    return f


def authorization(f,commit,sha):
    return dict(v1.authorization(f,commit,sha),protocol=PROTOCOL,parent_freeze=f['parent_freeze'])


@contextmanager
def case_rng(torch, device, seed):
    """Seed the two default streams the graph can touch and restore them on exit."""
    devices = [device.index] if device.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(devices[0]):
                torch.cuda.manual_seed(seed)
        yield torch.Generator(device=device).manual_seed(seed)


def run_image(infer, torch, device, image, seed, settings):
    with case_rng(torch,device,seed) as generator:
        raw = infer(image,processing_resolution=settings['processing_edge'],num_inference_steps=settings['steps'],
                    ensemble_size=settings['ensemble'],batch_size=1,match_input_resolution=True,
                    generator=generator,output_type='np').prediction
        if device.type=='cuda':
            torch.cuda.synchronize(device)
    require(raw.shape==(1,image.height,image.width,3), 'Foreign StableNormal output footprint')
    return v1.unit(raw[0])


def measure(torch, device, log, label, callback):
    if device.type=='cuda' and torch.cuda.is_initialized():
        torch.cuda.reset_peak_memory_stats(device)
    start = time.monotonic()
    row = dict(case=label,status='failed')
    try:
        result = callback()
        row['status'] = 'complete'
    finally:
        cuda = device.type=='cuda' and torch.cuda.is_initialized()
        row.update(seconds=time.monotonic()-start,
                   cuda_peak_allocated=int(torch.cuda.max_memory_allocated(device)) if cuda else None,
                   cuda_peak_reserved=int(torch.cuda.max_memory_reserved(device)) if cuda else None,
                   max_RSS_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024)
        with log.open('a') as fp:
            fp.write(json.dumps(row,allow_nan=False)+'\n')
    return result,row


def compare_replay(first, replay):
    a,valid_a = first
    b,valid_b = replay
    require(a.shape==b.shape and valid_a.shape==valid_b.shape==a.shape[:-1], 'Detached replay raster')
    changed = a!=b
    common = valid_a&valid_b
    angle = v1.angle(a[common],b[common])
    angle[~changed.any(axis=-1)[common]] = 0.
    return dict(vector_equal=bool(np.array_equal(a,b)),mask_equal=bool(np.array_equal(valid_a,valid_b)),
                components=int(a.size),differing_components=int(changed.sum()),
                differing_vector_pixels=int(changed.any(axis=-1).sum()),differing_mask_pixels=int((valid_a!=valid_b).sum()),
                max_abs_component_difference=float(np.max(np.abs(a.astype(np.float64)-b))),
                common_valid_angles_deg=dict(v1.angles(angle,valid_a.size),
                                             mean=float(angle.mean()) if angle.size else None,
                                             maximum=float(angle.max()) if angle.size else None))


def complete_inventory(f,out,execution,run,load_timing):
    cases = {name:(v,light) for name,v,light in v1.keys(f)}
    require(len(cases)+1==f['inference']['max_calls']==31 and REPLAY_CASE in cases,'Detached inference inventory')
    first_case = cases.pop(REPLAY_CASE)

    def save(name,case,path):
        v,light = case
        seed = f['inference']['seed']+v['camera']
        (n,valid),timer = run(name,v['rgb'][light],seed)
        np.savez_compressed(path,normal_model=n,valid=valid)
        v1.output_cap(out)
        row = dict(file=item(path),valid=int(valid.sum()),pixels=int(valid.size),seed=seed,
                   input=v['rgb'][light]['identity'],**timer)
        return (n,valid),row

    primary = out/'predictions'/f'{REPLAY_CASE}.npz'
    repeat = out/'replay-bell-0-L0.npz'
    a,first = save(REPLAY_CASE,first_case,primary)
    b,replay = save(REPLAY_CASE+'-replay',first_case,repeat)
    comparison = compare_replay(a,b)
    passed = comparison['vector_equal'] and comparison['mask_equal']
    write(out/'replay.json',dict(execution=execution,passed=passed,calls=2,model_load=load_timing,
                                primary=first,replay=replay,comparison=comparison))
    require(passed,'Same-seed Gate 36 V2 numeric replay differs')
    records = {REPLAY_CASE:first}
    for name,case in cases.items():
        _,records[name] = save(name,case,out/'predictions'/f'{name}.npz')
    timings = [load_timing,replay,*records.values()]
    envelope = {key:max((row[key] for row in timings if row[key] is not None),default=None)
                for key in ('cuda_peak_allocated','cuda_peak_reserved','max_RSS_bytes')}
    write(out/'predictions.json',dict(execution=execution,records=records,replay_exact=True,
          replay_seconds=replay['seconds'],replay_receipt=item(out/'replay.json'),calls=len(records)+1,
          model_load=load_timing,timed_inference_seconds=sum(row['seconds'] for row in [replay,*records.values()]),**envelope))


def predict(f,out,execution):
    import torch
    from experiments.stablenormal_gate36_native import predictor

    (out/'predictions').mkdir()
    device = torch.device('cuda:0')
    log = out/'inference-timings.jsonl'
    infer,loading = measure(torch,device,log,'model-load',lambda:predictor(f,torch))

    def run(name,src,seed):
        image = v1.rgb_image(src)
        return measure(torch,device,log,name,lambda:run_image(infer,torch,device,image,seed,f['inference']))
    complete_inventory(f,out,execution,run,loading)


def check_replay(out, execution):
    predictions = read(out/'predictions.json')
    replay = read(check(out/'replay.json',predictions['replay_receipt']))
    require(predictions['execution']==replay['execution']==execution
            and predictions['replay_exact'] and replay['passed'] and replay['calls']==2
            and replay['primary']==predictions['records'][REPLAY_CASE], 'Detached Gate 36 V2 replay')
    arrays = []
    for name,row in ((f'predictions/{REPLAY_CASE}.npz',replay['primary']),
                     ('replay-bell-0-L0.npz',replay['replay'])):
        with np.load(check(out/name,row['file']),allow_pickle=False) as z:
            arrays.append((z['normal_model'],z['valid']))
    compared = compare_replay(*arrays)
    require(compared==replay['comparison'] and compared['vector_equal'] and compared['mask_equal'],
            'Replay evidence differs from the recorded exact result')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','predict','evaluate'))
    parser.add_argument('--commit',required=True)
    parser.add_argument('--freeze-sha256',required=True)
    parser.add_argument('--authorization',required=True,type=Path)
    args = parser.parse_args()
    f = plan(args.freeze_sha256)
    v1.revision(ROOT,args.commit)
    require(read(args.authorization)==authorization(f,args.commit,args.freeze_sha256),
            'Exact separate Gate 36 V2 approval required')
    require(Path(sys.executable).absolute()==v1.ASSETS/'venv/bin/python3'
            and platform.python_version()==f['resources']['python']
            and {k:version(k) for k in f['runtime']}==f['runtime'], 'Detached isolated runtime')
    out = Path(f['output'])
    if args.phase=='preflight':
        require(not os.path.lexists(out), 'Gate 36 V2 output already consumed')
        v1.data_files(f)
        v1.model_files(f)
        print(out)
        return
    check(out/'freeze.json',item(ROOT/FREEZE))
    auth = item(args.authorization)
    check(out/'authorization.json',auth)
    execution = dict(protocol=PROTOCOL,commit=args.commit,freeze_sha256=args.freeze_sha256,
                     authorization_sha256=auth['sha256'])
    if args.phase=='predict':
        v1.model_files(f)
        predict(f,out,execution)
    else:
        from experiments.analyze_stablenormal_gate36 import evaluate
        check_replay(out,execution)
        v1.data_files(f)
        evaluate(f,out)
    v1.output_cap(out)


if __name__=='__main__':
    main()
