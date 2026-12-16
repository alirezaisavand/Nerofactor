"""Exact authorization and input binding for the Sphere V2 50k–300k continuation."""
from pathlib import Path
from shutil import disk_usage

from benchmarks import sphere_native_pilot as pilot
from infrastructure.signatures import require

g = pilot.gate
ROOT = g.ROOT
FREEZE = 'docs/protocols/SPHERE_V2_NATIVE_CONTINUATION_V1.freeze.json'
PROTOCOL = 'sphere-v2-native-continuation-v1'
OUTPUT = '/home/isavand/paper/evidence/sphere-v2-native-continuation-v1-e9a45553520f4e5585665968eae550e'
PARENT = Path(pilot.OUTPUT)
EVIDENCE = 'docs/results/anisotropic_geometry/native-pilot-v2-complete/execution-manifest.json'
BASELINE = 'docs/results/anisotropic_geometry/baseline-v2-scoring-complete/artifact-manifest.json'
AUDIT = 'docs/results/anisotropic_geometry/native-continuation-v1-preparation/saved-state-audit.json'
STEPS = (150000,300000)
START = 50000
ARMS = pilot.ARMS
PHASES = tuple(f'{arm}/replay-{tag}' for arm in ARMS for tag in ('a','b'))+(
    'admission','I-A/train','T-A/train','pair','I-A/evaluate','T-A/evaluate','verify')
FILES = ('benchmarks/sphere_native_continuation.py','experiments/run_sphere_native_continuation.py',
         'experiments/sphere_native_continuation_train.py','experiments/sphere_native_continuation_score.py',
         'experiments/run_sphere_native_continuation.sh','experiments/sphere_native_continuation_tensor.py',
         'tests/test_sphere_native_continuation.py')


def proposal():
    parent = g.read(ROOT/pilot.FREEZE)
    archive = g.read(ROOT/EVIDENCE)
    control = g.read(ROOT/BASELINE)
    require(g.digest(ROOT/pilot.FREEZE)==archive['freeze_sha256']
            and archive['source']==str(PARENT) and all(v==0 for v in archive['exit_codes'].values()),
            'Parent execution identity differs')
    paths = ('training.json','continuation.json','continuation-rng.npz','composed-ray-order-1.npy',
             'ray-and-rng.sha256')
    parents = {}
    for arm in ARMS:
        prefix=f'{arm}/train/'
        items={k:archive['files'][prefix+k] for k in paths}
        receipt=g.read(g.check(PARENT/prefix/'training.json',items['training.json']))
        name=receipt['endpoint_relative']
        items[name]=archive['files'][prefix+name]
        require(items[name]==receipt['endpoint_checkpoint'] and receipt['adam_returns']==START,
                'Detached 50k endpoint')
        parents[arm]=dict(root=str(PARENT/prefix),files=items,checkpoint=name)
    worker=set(parent['training_code'])|set(FILES[:3])
    files=set(parent['project_files'])|set(FILES)|{EVIDENCE,BASELINE,AUDIT,pilot.FREEZE,
           'docs/results/anisotropic_geometry/native-pilot-v2-complete/metrics.json'}
    work=dict(updates=250000,validation_calls=50,periodic_saves=250,best_saves=50,
              train_rays=250000*512,validation_rays=50*72900,shuffle_permutations=1,
              train_sample_slots=250000*512*160,validation_sample_slots=50*72900*160)
    return dict(parent,protocol=PROTOCOL,output=OUTPUT,endpoint=STEPS[-1],steps=list(STEPS),
        start=START,parent_identity={k:archive[k] for k in ('commit','freeze_sha256','authorization_sha256','acquisition_seal')},
        parents=parents,work=work,reads=dict(replay=1,train=1,evaluate=2),
        replay=dict(arms=2,independent_workers_per_arm=2,updates_per_worker=1,first_absolute_iteration=START,
                    cpu_gpu_rng_observations=8),
        tensor=dict(mesh_vertices_cap=1000000,batch=8192,validation_rays=72900,
                    validation_sample_slots=72900*160,orientation_gap=.01,view='5',
                    grid_tiles_per_checkpoint=512),
        baseline_archive=dict(path=str(Path(control['output'])/'analysis/verification.json'),
            identity=control['verification'],material_to_arm={'anisotropic':'N-I','isotropic':'N-A'}),
        resources=dict(parent['resources'],replay_inner_seconds=2670,replay_watchdog_seconds=2700,
                       train_inner_seconds=50340,train_watchdog_seconds=50400,
                       batch_watchdog_seconds=145800,batch_free_bytes=64*1024**3),
        scoring=dict(parent['scoring'],primary_ray_slots=9*100*1080**2,
                     distance_query_slots=2*262144*17,tensor_primary_ray_slots=5*72900),
        screen=dict(parent['screen'], primary='shared policy at fixed 300k',tail_relative_harm=.10),
        project_files={k:g.item(ROOT/k) for k in sorted(files)},
        training_code={k:g.item(ROOT/k) for k in sorted(worker)})


def plan(digest):
    f=g.read(ROOT/FREEZE)
    require(g.digest(ROOT/FREEZE)==digest and f['protocol']==PROTOCOL,'Continuation freeze differs')
    worker=ROOT==Path('/worker')
    files=f['training_code' if worker else 'project_files']
    if worker:
        require({p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()}
                ==set(files)|{FREEZE,'training-worker'},'Unexpected worker sources')
    for name,item in files.items():
        g.check(ROOT/name,item)
    return f


def authorization(f,commit,digest):
    return dict(approved=True,launches=1,retries=0,commit=commit,freeze_sha256=digest,
                protocol=PROTOCOL,output=f['output'],phases=list(PHASES),
                acquisition_seal=f['acquisition_seal'],gpu_image=f['image'],
                parent_identity=f['parent_identity'],parents=f['parents'],work=f['work'],
                replay=f['replay'],reads=f['reads'],evaluation_steps=f['steps'],
                tensor=f['tensor'],screen=f['screen'],resources=f['resources'],scoring=f['scoring'],
                baseline_checkpoint_reads=0,updates_beyond_endpoint=0)


def approval(f,args,path):
    require(not path.is_symlink() and g.digest(path)==args.authorization_sha256
            and g.read(path)==authorization(f,args.commit,args.freeze_sha256),'Exact continuation approval required')


def preflight(f):
    require(f==proposal(),'Continuation source differs')
    target=Path(f['output'])
    require(not target.exists() and not target.is_symlink() and
            disk_usage(target.parent).free>=f['resources']['batch_free_bytes'],'Continuation output is unavailable')
    # Numeric sidecars and receipts only. The checkpoint is checked by its
    # authorized worker before its first deserialization.
    for arm in ARMS:
        row=f['parents'][arm]
        for name,item in row['files'].items():
            if name!=row['checkpoint']:
                g.check(Path(row['root'])/name,item)
    old=f['baseline_archive']
    g.check(Path(old['path']),old['identity'])
