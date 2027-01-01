"""Frozen fitting-only StableNormal admission and conditional T-A screen."""
import argparse
from pathlib import Path
from shutil import copyfile
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import run_smoothcylinder_transfer as transfer
from experiments import run_sphere_nero_baseline as legacy
from experiments import smoothcylinder_normal_train as training
from infrastructure.signatures import require

g=transfer.g
ROOT=transfer.ROOT
FREEZE='docs/protocols/SMOOTHCYLINDER_NORMAL_SCREEN_V1.freeze.json'
PROTOCOL='smoothcylinder-normal-screen-v1'
OUTPUT=Path('/home/isavand/paper/evidence/smoothcylinder-normal-screen-v1-d7aa89790785459d868043e7632109d')
ENTRY='experiments/run_smoothcylinder_normal.py'
LAUNCH='experiments/run_smoothcylinder_normal.sh'
PHASES=('predict','admit','T-A/train','pair','T-A/evaluate','verify')
CONTROLS='docs/results/anisotropic_geometry/smoothcylinder-native-transfer-complete/'
OFFLINE='docs/results/anisotropic_geometry/smoothcylinder-native-transfer-native-complete/offline-training-admission.json'
PREDICT_SECONDS=4800
ADMIT_SECONDS=1800
MAX_PREDICTION_BYTES=5*2**30
READS=1+len(training.STEPS)

if __name__=='__mp_main__':
    legacy.native.activate_official()


def identity(args):
    return {k:getattr(args,k) for k in ('commit','freeze_sha256','authorization_sha256')}


def context(f,args,phase):
    return transfer.context(f,args,phase)


def authorization(f,commit,digest):
    return dict(approved=True,launches=1,retries=0,protocol=PROTOCOL,commit=commit,freeze_sha256=digest,
                output=f['output'],phases=list(PHASES),image=f['image'],work=f['work'],resources=f['resources'],
                scoring=f['scoring'],prior=f['prior'],control=f['control'],guidance=f['guidance'],
                acquisition_seal=f['acquisition_seal'],owned_checkpoint_reads=READS,historical_checkpoint_reads=0)


def approval(f,args,path):
    require(g.digest(path)==args.authorization_sha256 and g.read(path)==authorization(f,args.commit,args.freeze_sha256),
            'Exact controlled normal-screen authorization required')


def load_plan(digest):
    f=g.read(ROOT/FREEZE)
    require(g.digest(ROOT/FREEZE)==digest and f['protocol']==PROTOCOL and f['output']==str(OUTPUT),
            'Detached normal-screen freeze')
    worker=ROOT==Path('/worker')
    files=f['training_code' if worker else 'project_files']
    for name,item in files.items():
        g.check(ROOT/name,item)
    if worker:
        require({p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()}
                ==set(files)|{FREEZE,'training-worker'} and not any(p.is_symlink() for p in ROOT.rglob('*')),
                'Foreign training worker files')
    return f


def historical(f):
    control=f['control']
    a=Path(control['train'])
    b=Path(control['evaluate'])
    for folder,key in ((a,'train_files'),(b,'evaluate_files')):
        for name,item in control[key].items():
            g.check(folder/name,item)
    return a,b


def preflight(f):
    from experiments import smoothcylinder_normal_prior as prior
    # Reuse canonical native checks without changing or reopening the original run.
    original=g.read(g.check(ROOT/transfer.FREEZE,f['project_files'][transfer.FREEZE]))
    projected=dict(original,output=str(OUTPUT),resources=f['resources'])
    with patch.object(transfer,'proposal',lambda:projected),patch.object(transfer,'OUTPUT',OUTPUT):
        transfer.preflight(projected)
    historical(f)
    prior.check_inputs(f)


def stage(f):
    with patch.object(transfer,'OUTPUT',OUTPUT),patch.object(transfer,'FREEZE',FREEZE):
        transfer.stage(f)


def finished(f,args,root):
    from experiments.sphere_nero import ACCESS
    binder=training.sphere.parent.bind_method
    read=binder(g.completed_training,[
        ("a['last_validation']['camera']=='58'","a['last_validation']['camera']=='5'"),
        ("a['adam_returns']==STEP and a['validation_calls']==60","a['adam_returns']==STEP and a['validation_calls']==10"),
        ("a['periodic_saves']==300","a['periodic_saves']==50"),
        ('workspace/data/model/bell_shape/model.pth','workspace/data/model/sphere_T-A/model.pth'),
        ("a['data_access']=={role:{key:n for key in ('rgb','K','pose')}\n"
         "                                   for role,n in (('train',122),('validation',1))}","a['data_access']==ACCESS"),
    ],context=context,ACCESS=ACCESS,KEEP=training.KEEP,STEP=training.STOP)
    return read(f,args,root)


def pairing(f,args):
    from experiments import score_sphere_nero as score
    import numpy as np

    a,_=historical(f); b=OUTPUT/'T-A/train'
    require((OUTPUT/'T-A/train-exit-code.txt').read_text().strip()=='0'
            and (OUTPUT/'T-A/train-container-absent.txt').read_text().strip()=='absent','Native training did not complete')
    args.arm='T-A'
    r=finished(f,args,b)
    require(r['initializer']==f['control']['initializer'] and
            r['retained_network_sha256']['1000']==f['control']['prefix_network']
            and r['observed_ray_batches']==training.STOP and r['observed_shuffles']==1,
            'T-A prefix or ray accounting differs')
    old=np.memmap(a/'ray-and-rng.sha256',mode='r',dtype=np.uint8,shape=(300000,3,32))[:training.STOP]
    stream=score.replay_rays(b,f['work'])
    parity={k:score.divergence(old[:,i],stream[:,i]) for i,k in enumerate(('rays','cpu_rng','cuda_rng'))}
    g.write(OUTPUT/'pairing.json',dict(identity(args),parity=parity,training=g.item(b/'training.json')))
    require(parity['rays']['differing_updates']==parity['cuda_rng']['differing_updates']==0,
            'Historical T-A main rays or CUDA stream differ')


def extract(f,args,out,r,torch,budget,progress):
    sphere=training.sphere
    binder=sphere.parent.bind_method
    extract_field=binder(sphere.extract,[
        ("row['step'] in (50000,150000,300000)","row['step'] in STEPS"),
    ],STEPS=training.STEPS)
    fn=binder(legacy.extract,[
        ('    from experiments import sphere_nero as adapter\n',''),
        ("receipt['endpoint_relative'] if step==300000","receipt['endpoint_relative'] if step==STOP"),
        ("receipt['endpoint_checkpoint'] if step==300000","receipt['endpoint_checkpoint'] if step==STOP"),
        ("receipt['endpoint_network_sha256'] if step==300000","receipt['endpoint_network_sha256'] if step==STOP"),
    ],b=SimpleNamespace(STEPS=training.STEPS,completed_training=finished),
       adapter=SimpleNamespace(configuration=transfer.configuration,extract=extract_field,parent=sphere.parent),
       STOP=training.STOP)
    with transfer.shader(f,args.arm):
        fn(f,args,out,r,torch,budget,progress)


def native_entry():
    binder=training.sphere.parent.bind_method
    reads=binder(legacy.owned_reads.__wrapped__,[
        ('len(b.STEPS)','len(STEPS)'),
    ],STEPS=training.STEPS)
    # Build from the actual native entry to keep approval, JIT and read guards in scope.
    dispatch=SimpleNamespace(**{**vars(g),'approval':approval,'context':context})
    return binder(legacy.native.native,[
        ('    from importlib.metadata import version',
         "    f=dict(f,arm=args.arm,rgb_files=f['arms'][args.arm]['files'],\n"
         "        calibration_subset_sha256=f['arms'][args.arm]['files']['cameras.json']['sha256'])\n"
         '    from importlib.metadata import version'),
        ('owned_checkpoint_read(torch,r):','owned_reads(torch,r,active):'),
        ('                from experiments.bell_nero_gate29_train import run\n                run(',
         '                train('),
        ('                from experiments.bell_nero_gate29_evaluate import run\n                run(',
         '                extract('),
        ("r['checkpoint_loads']==1","r['checkpoint_loads']==(1 if active=='train' else len(STEPS))"),
    ],g=dispatch,owned_reads=reads,train=training.train,extract=extract,STEPS=training.STEPS)


def launcher():
    body=transfer.launcher()
    for old,new in ((transfer.ENTRY,ENTRY),(transfer.FREEZE,FREEZE),(transfer.LAUNCH,LAUNCH),
                    ('SMOOTHCYLINDER_TRANSFER_AUTH','SMOOTHCYLINDER_NORMAL_AUTH'),
                    ('300600s','36000s'),('10800 10740','3600 3540'),
                    ('for arm in N-A T-A; do','for arm in T-A; do'),
                    ('cpu_phase verify 14400','cpu_phase verify 3600')):
        require(body.count(old)==(2 if old=='SMOOTHCYLINDER_TRANSFER_AUTH' else 1),'Launcher source differs')
        body=body.replace(old,new)
    a=body.index('launch T-A train ')
    b=body.index('# Verify paired initialization',a)
    body=body[:a]+'''export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XFORMERS_DISABLED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
predict_code=0
CUDA_VISIBLE_DEVICES=0 timeout --foreground --signal=TERM --kill-after=30s 4800s \
    taskset -c 0-3 /home/isavand/paper/evidence/stablenormal-gate36-assets-v1/venv/bin/python3 -B \
    "$entry" predict "${args[@]}" >"$out/predict-console.txt" 2>&1 || predict_code=$?
printf '%s\\n' "$predict_code" >"$out/predict-exit-code.txt"
test "$predict_code" = 0
'''+body[b:]
    body=body.replace('cpu_phase pair 3600', '''cpu_phase admit 1800
if test ! -f "$out/orientation/targets.json"; then
    printf 'StableNormal prior insufficient; geometry skipped\\n'
    exit 0
fi
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
launch T-A train 21600 21540 "$out/worker" /worker \
    --mount "type=bind,src=$rgb_i,dst=/inputs/training,readonly" \
    --mount "type=bind,src=$out/orientation,dst=/inputs/orientation,readonly"
cpu_phase pair 600''')
    return body


def main():
    if sys.argv[1:]==['launcher']:
        print(launcher(),end='')
        return
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','stage','predict','admit','train','pair','evaluate','verify'))
    parser.add_argument('--arm',choices=('T-A',))
    for key in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+key,required=True)
    parser.add_argument('--authorization',type=Path)
    args=parser.parse_args()
    f=load_plan(args.freeze_sha256)
    if args.phase in ('train','evaluate'):
        require(args.arm=='T-A','Only the guided T-A arm is owned')
        native_entry()(f,args)
        return
    transfer.base.clean(args.commit)
    approval(f,args,args.authorization or OUTPUT/'authorization.json')
    if args.phase in ('preflight','stage'):
        (preflight if args.phase=='preflight' else stage)(f)
        for value in (OUTPUT,f['image'],OUTPUT/'rgb',OUTPUT/'rgb',f['outside_mask_path'],f['jit_cache_root']):
            print(value)
    elif args.phase in ('predict','admit'):
        from experiments import smoothcylinder_normal_prior as prior
        getattr(prior,args.phase)(f,args,OUTPUT)
    elif args.phase=='pair':
        pairing(f,args)
    else:
        from experiments import score_smoothcylinder_normal as score
        score.run(f,args,OUTPUT)


if __name__=='__main__':
    main()
