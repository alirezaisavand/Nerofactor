"""Versioned Gate 34 150k screen, reusing the sealed full-endpoint lifecycle."""
import inspect
from pathlib import Path
import sys
from types import FunctionType
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from benchmarks.bell_nero_gate29 import check, read
from experiments import bear_full_endpoint_gate34 as full
from experiments import bear_full_endpoint_gate34_train as study
from experiments import bear_screen_gate34_train as train
from experiments.bell_tensor_gate16_v2 import replace
from infrastructure.signatures import require
from infrastructure.stage_sources import ROOT, digest

PROTOCOL='bear-geometry-screen-gate34-v3'
FREEZE='docs/protocols/BEAR_GEOMETRY_SCREEN_GATE34_V3.freeze.json'
PARENT_SHA='95689ecee3ff88bfa963d08a1c7c0c65a1e369c52ebc4557c9e1b2000b3e1507'

if __name__=='__mp_main__':
    from infrastructure.bell_geometry_workers_v2 import bootstrap_geometry_worker
    bootstrap_geometry_worker()


def extraction_source():
    from experiments.bear_gate31_native import geometry_endpoint
    return replace(inspect.getsource(geometry_endpoint), (
        ("training['adam_returns']==300000","training['adam_returns']==STOP"),
        ('own_checkpoint(selected,300000,','own_checkpoint(selected,STOP,'),
    ))


def plan(sha):
    path=ROOT/FREEZE
    require(digest(path)==sha,'Detached Gate 34 screen digest')
    f=read(path)
    parent=full.plan(PARENT_SHA)
    changed={'protocol','output','updates_per_arm','geometry_checkpoints','generated_trainer_SHA256',
             'work','resources','native_sources','host_sources','state_work','scheduler_end','full_freeze'}
    require(all(f[k]==v for k,v in parent.items() if k not in changed),'Changed Gate 34 science or acquisition')
    require(f['protocol']==PROTOCOL and f['full_freeze']==dict(path=full.FREEZE,sha256=PARENT_SHA)
            and f['updates_per_arm']==train.STOP and f['scheduler_end']==train.HORIZON
            and f['geometry_checkpoints']==list(train.KEEP) and f['state_work']==train.STATE_WORK
            and f['generated_trainer_SHA256']=={
                k:full.fingerprint(fn) for k,fn in dict(geometry_train=train.geometry_train,native_binding=train.native_binding,
                                                       extraction=extraction_source).items()}
            and f['work']=={'geometry_train':{k:v//2 for k,v in parent['work']['geometry_train'].items()},
                            'geometry_extract':parent['work']['geometry_extract']}
            and f['resources']==dict(parent['resources'],geometry_train_outer_seconds=72000,
                                     geometry_train_inner_seconds=71940,batch_seconds=181800),
            'Detached 150k screen work or source binding')
    for name,identity in f['native_sources'].items():
        check(ROOT/name,identity)
    return f


def authorization(f,commit,sha):
    a=full.authorization(f,commit,sha)
    return dict(a,protocol=PROTOCOL,updates_per_arm=train.STOP,scheduler_end=train.HORIZON,
                state_work=f['state_work'],full_freeze=f['full_freeze'],
                owned_cpu_checkpoint_reads={p:[1000] if p.endswith('-train') else [train.STOP] for p in full.PHASES},
                continuation_updates=0)


def approval(f,args,path):
    require(path==path.resolve() and digest(path)==args.authorization_sha256
            and read(path)==authorization(f,args.commit,args.freeze_sha256),'Exact Gate 34 screen approval required')


def host_inputs(f):
    full.host_inputs(full.plan(PARENT_SHA))
    for name,identity in f['host_sources'].items():
        check(ROOT/name,identity)


def stage(f,batch):
    # Reuse staging and preserve both immutable freezes under their original paths.
    scoped=FunctionType(full.stage.__code__,dict(full.stage.__globals__,FREEZE=FREEZE))
    scoped(f,batch)


def native(f,args):
    from experiments import bear_gate31_native as body

    approval(f,args,Path('/authorization.json'))
    # Validate the source before replacing the endpoint loader's absolute step.
    ns=dict(vars(body),STOP=train.STOP)
    exec(compile(extraction_source(),'gate34-screen-extraction','exec'),ns)
    scoped=FunctionType(full.native.__code__,dict(full.native.__globals__,approval=approval,train=train))
    with patch.object(body,'geometry_endpoint',ns['geometry_endpoint']):
        scoped(f,args)


def main():
    source=replace(inspect.getsource(full.main),(
        ('from experiments.analyze_bear_full_endpoint_gate34 import verify',
         'from experiments.analyze_bear_screen_gate34 import verify'),))
    ns=dict(vars(full),plan=plan,approval=approval,host_inputs=host_inputs,stage=stage,
            native=native,FREEZE=FREEZE,__doc__=__doc__)
    exec(compile(source,'gate34-screen-dispatch','exec'),ns)
    return ns['main']()


if __name__=='__main__':
    main()
