"""Evaluate the sealed Gate 36 V2 predictions in a fresh CPU-only output."""
import hashlib
from importlib import import_module
from importlib.metadata import version
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
FOREIGN = Path('/usr/local/anaconda3/lib/python3.11/site-packages')
PARENT = 'e8bfaab14f247e3e1dfd65632548e8ce6b3f7938'
INFERENCE_COMMIT = '930bfb6adb019f82f8e5063c63ffdaaa019f19de'
FREEZE_SHA = '6055fb8512d5d1b1d257fe061339cd007aacc8f4da87f1b9dc9a235d61d396e5'
AUTH_SHA = '43aac0f55b79c40baddd96eb64e658485bf0b0c49926b4317347d5798431a266'
MANIFEST = 'docs/results/publication_gate36/failed-evaluation-v2/execution-manifest.json'
OUTPUT = Path('/home/isavand/paper/evidence/stablenormal-feasibility-gate36-v2-cpu-eval-v1-094b40a81bea4b08ba145e0d4bfb5004')
SMOKE_RAYS = 5


def git(*args):
    return subprocess.check_output(['git','-C',str(ROOT),*args])


def isolate():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Gate 36 recovery requires a CPU-only process')
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != FOREIGN]
    sys.path.insert(0,str(ROOT))
    cpus = sorted(os.sched_getaffinity(0))[:4]
    if len(cpus) != 4:
        raise RuntimeError('The frozen CPU worker requires four CPUs')
    os.sched_setaffinity(0,cpus)
    return cpus


def authenticate(g, v2, f, np):
    execution = dict(protocol=v2.PROTOCOL,commit=INFERENCE_COMMIT,freeze_sha256=FREEZE_SHA,
                     authorization_sha256=AUTH_SHA)
    archived = git('show',f'{PARENT}:{MANIFEST}')
    g.require((ROOT/MANIFEST).read_bytes()==archived,'Detached original execution manifest')
    g.require(hashlib.sha256(git('show',f'{INFERENCE_COMMIT}:{v2.FREEZE}')).hexdigest()==FREEZE_SHA,
              'Inference source did not contain the accepted freeze')
    manifest = g.read(ROOT/MANIFEST)
    source = Path(f['output'])
    g.require(str(source)==manifest['output'] and manifest['execution']==execution and manifest['exit_code']==1,
              'Detached V2 execution')
    for name,identity in manifest['files'].items():
        g.check(source/name,identity)
    for name,identity in manifest['ancillary'].items():
        g.check(source.parent/name,identity)
    g.require(v2.digest(source/'freeze.json')==FREEZE_SHA
              and v2.digest(source/'authorization.json')==AUTH_SHA
              and g.read(source/'authorization.json')==v2.authorization(f,INFERENCE_COMMIT,FREEZE_SHA),
              'Detached V2 authorization')
    v2.check_replay(source,execution)
    g.data_files(f)
    receipt = g.read(source/'predictions.json')
    cases = {case:(view,light) for case,view,light in g.keys(f)}
    g.require(len(cases)==30 and receipt['calls']==31 and set(receipt['records'])==set(cases)
              and {p.stem for p in (source/'predictions').glob('*.npz')}==set(cases),'Detached V2 case inventory')

    (OUTPUT/'predictions').mkdir()
    shutil.copyfile(source/'predictions.json',OUTPUT/'predictions.json')
    g.check(OUTPUT/'predictions.json',manifest['files']['predictions.json'])
    for case,(view,light) in cases.items():
        row = receipt['records'][case]
        name = f'predictions/{case}.npz'
        g.require(row['input']==view['rgb'][light]['identity'] and row['seed']==f['inference']['seed']+view['camera']
                  and row['file']==manifest['files'][name],'Detached V2 prediction input or file identity')
        with np.load(source/name,allow_pickle=False) as z:
            w = z['normal_model']
            ok = z['valid']
            shape = tuple(f[case.split('-')[0]]['size'])
            g.require(ok.shape==shape and w.shape==(*shape,3) and w.dtype==np.float32 and ok.dtype==np.bool_
                      and int(ok.sum())==row['valid'] and ok.size==row['pixels'] and np.isfinite(w).all()
                      and (w[~ok]==0).all(),'Detached V2 numerical export')
        shutil.copyfile(source/name,OUTPUT/name)
        g.check(OUTPUT/name,row['file'])
    g.output_cap(OUTPUT)
    return execution,manifest


def smoke(g, np, metric_scene, visible, signed_visible_normals):
    mesh = OUTPUT/'analytic-smoke.ply'
    mesh.write_text('ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\n'
                    'property float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n'
                    '0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n')
    scene,_,_ = metric_scene(mesh)
    rays = np.array([[.25,.25,1.,0.,0.,-1.],[.25,.25,2.,0.,0.,-1.],[.25,.25,-3.,0.,0.,1.],
                     [.8,.8,1.,0.,0.,-1.],[.25,.25,1.,0.,0.,1.]])
    g.require(len(rays)==SMOKE_RAYS<=64,'Detached analytic ray budget')
    depth,normals = visible(scene,rays)
    hit = np.isfinite(depth)
    np.testing.assert_array_equal(hit,[True,True,True,False,False])
    np.testing.assert_allclose(depth[hit],[1.,2.,3.],atol=1e-6,rtol=0.)
    np.testing.assert_allclose(normals[hit],[[0.,0.,1.]]*3,atol=1e-6,rtol=0.)
    _,_,angles,backfaces = signed_visible_normals(normals,-normals,rays[:,3:],hit,hit)
    np.testing.assert_allclose(angles,[0.,0.],atol=1e-6,rtol=0.)
    g.require(backfaces==1,'Detached analytic signed-facing result')
    g.write(OUTPUT/'analytic-smoke.json',dict(calls=1,rays=len(rays),hit=hit.tolist(),
            distances=[float(t) if h else None for t,h in zip(depth,hit)],
            raw_hit_normals=normals[hit].tolist(),signed_facing_error_deg=angles.tolist(),backfaces_excluded=backfaces))


def main(commit):
    cpus = isolate()
    import numpy as np
    from experiments import stablenormal_gate36 as g, stablenormal_gate36_v2 as v2
    from experiments.analyze_bear_gate31 import metric_scene, signed_visible_normals, visible
    from experiments.analyze_stablenormal_gate36 import evaluate

    g.revision(ROOT,commit)
    g.require(git('rev-parse','HEAD^').decode().strip()==PARENT,'Foreign recovery source parent')
    f = v2.plan(FREEZE_SHA)
    g.require(Path(sys.executable).absolute()==g.ASSETS/'venv/bin/python3'
              and platform.python_version()==f['resources']['python'],'Unexpected CPU evaluation interpreter')
    runtime = {k:version(k) for k in f['runtime']}
    g.require(runtime==f['runtime'],'Changed inherited package versions')
    modules = {k:import_module(k) for k in ('numpy','scipy','matplotlib','open3d','sklearn')}
    from threadpoolctl import threadpool_info
    pools = threadpool_info()
    g.require(all(p['num_threads']<=4 for p in pools),'CPU thread limit not applied')
    execution,manifest = authenticate(g,v2,f,np)
    ceiling = dict(gpu_inference_calls=0,bear_closest_rays=f['work']['bear_closest_rays'],
                   mutual_visibility_rays=f['work']['mutual_visibility_rays'],analytic_smoke_rays=64,
                   optimizer_updates=0,historical_checkpoint_reads=0,independent_rendering=0,
                   seconds=3600,kill_grace_seconds=30,outputs_bytes=f['resources']['outputs_bytes'],
                   cpu_threads=4,retries=0)
    g.write(OUTPUT/'continuation.json',dict(protocol='stablenormal-gate36-v2-cpu-only-recovery-v1',
            source_commit=commit,source_parent=PARENT,inference=execution,inference_output=manifest['output'],
            inference_manifest=g.item(ROOT/MANIFEST),authenticated_predictions=30,
            evaluator=f['sources']['experiments/analyze_stablenormal_gate36.py'],output=str(OUTPUT),
            ceiling=ceiling,environment=dict(executable=sys.executable,python=platform.python_version(),
            versions=runtime,excluded_site_packages=str(FOREIGN),sys_path=sys.path,affinity=cpus,
            threadpools=pools,modules={k:dict(version=m.__version__,file=m.__file__) for k,m in modules.items()})))
    smoke(g,np,metric_scene,visible,signed_visible_normals)
    print('Authenticated 30 predictions and exact replay. Five analytic rays passed.',flush=True)
    start = time.monotonic()
    evaluate(f,OUTPUT)
    report = g.read(OUTPUT/'evaluation.json')
    g.write(OUTPUT/'completion.json',dict(status='complete',seconds=time.monotonic()-start,
            work=dict(report['work'],analytic_smoke_rays=SMOKE_RAYS,gpu_inference_calls=0),
            files={name:g.item(OUTPUT/name) for name in ('evaluation.json','bear-comparison.pdf','bell-comparison.pdf')}))
    g.output_cap(OUTPUT)
    print('Frozen Gate 36 CPU evaluation complete.',flush=True)


if __name__=='__main__':
    main(sys.argv[1])
