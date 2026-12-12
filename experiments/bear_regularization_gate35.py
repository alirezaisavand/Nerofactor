"""Run two fresh 150k Bear regularization contrasts against authenticated Gate 34 A."""
import inspect
from pathlib import Path
from shutil import copyfile, disk_usage
import sys
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from benchmarks.bell_nero_gate29 import check, item, read
from experiments import bear_full_endpoint_gate34 as full
from experiments import bear_regularization_gate35_train as train
from experiments import bear_screen_gate34 as screen
from experiments.bell_tensor_gate16_v2 import replace
from infrastructure.signatures import require
from infrastructure.stage_sources import ROOT, digest

PROTOCOL = 'bear-geometry-regularization-gate35-v1'
FREEZE = 'docs/protocols/BEAR_GEOMETRY_REGULARIZATION_GATE35_V1.freeze.json'
PARENT_SHA = 'd0d4e63745dd3b6f92658f97cc245ba3fbfa2ea481b255dba2274bbebc45fa1b'
CONTROL_RESULT = 'docs/results/publication_gate34/complete-v3'
PHASES = tuple(f'{arm}-{phase}' for arm in train.ARMS for phase in ('train','extract'))
OFFLINE = dict(full.OFFLINE, held_primary_rays=full.OFFLINE['held_primary_rays']*3//2,
               tray_profile_rays=full.OFFLINE['tray_profile_rays']*5//4)
DIAGNOSTICS = dict(forward_steps=list(train.CURVATURE_STEPS), late_gradient_steps=list(train.LATE),
    near_abs_SDF=train.NEAR_SDF, additional_forwards=0,
    per_arm={arm:dict(curvature_sample_slots=len(train.CURVATURE_STEPS)*train.SLOTS,
                      excluded_reverse_sweeps=0 if factors['curvature'] else len(train.prefix.PROBES),
                      late_reverse_sweeps=3*len(train.LATE)) for arm,factors in train.ARMS.items()})


if __name__=='__mp_main__':
    from infrastructure.bell_geometry_workers_v2 import bootstrap_geometry_worker
    bootstrap_geometry_worker()


def plan(sha):
    path = ROOT/FREEZE
    require(digest(path)==sha, 'Detached Gate 35 digest')
    f = read(path)
    parent = screen.plan(PARENT_SHA)
    overrides = dict(protocol=PROTOCOL, arms=list(train.ARMS), phase_order=list(PHASES), factors=train.ARMS,
                     offline=OFFLINE, diagnostics=DIAGNOSTICS,
                     screening_freeze=dict(path=screen.FREEZE,sha256=PARENT_SHA),
                     generated_trainer_SHA256={k:full.fingerprint(fn) for k,fn in dict(geometry_train=train.geometry_train,
                         native_binding=train.native_binding, early_observer=train._early_before,
                         extraction=screen.extraction_source).items()})
    sources = ('native_sources','host_sources')
    require(set(f)==((set(parent)-{'prefix'})|set(overrides)|{'control'}), 'Unexpected Gate 35 freeze keys')
    require(all(f[k]==v for k,v in overrides.items()), 'Detached Gate 35 definitions')
    ignored = set(overrides)|{'output','prefix',*sources}
    require(all(f[k]==v for k,v in parent.items() if k not in ignored), 'Changed Gate 34 settings inherited by Gate 35')
    for k in sources:
        require(all(f[k].get(n)==v for n,v in parent[k].items()), 'Changed inherited source identities')
    for name,identity in f['native_sources'].items():
        check(ROOT/name,identity)
    require(f['control']['root']==parent['output'] and f['control']['identity']['freeze_sha256']==PARENT_SHA,
            'Detached Gate 34 common-control batch')
    return f


def authorization(f,commit,sha):
    return dict(approved=True, protocol=PROTOCOL, commit=commit, freeze_sha256=sha,
                output=f['output'], image=f['image'], geometry_source=f['scientific_sources']['geometry'], seed=6033,
                acquisition=f['acquisition_manifest'], reference_scan=f['reference'], control=f['control'],
                screening_freeze=f['screening_freeze'], phase_order=[*PHASES,'verify'], arms=f['arms'], factors=f['factors'],
                initial_mask=.1, inner_normalization='original', scheduler_end=f['scheduler_end'],
                updates_per_arm=f['updates_per_arm'], checkpoints=f['geometry_checkpoints'],
                owned_cpu_checkpoint_reads={p:[1000] if p.endswith('-train') else [train.screen.STOP] for p in PHASES},
                work=f['work'], prefix_work=f['prefix_work'], diagnostics=f['diagnostics'], state_work=f['state_work'],
                resources=f['resources'], offline=f['offline'], regional=f['regional'],
                launches=1, retries=0, historical_checkpoint_reads=0, continuation_updates=0, material_updates=0,
                independent_rendering=0, segmentation_inferences=0)


def approval(f,args,path):
    require(path==path.resolve() and digest(path)==args.authorization_sha256
            and read(path)==authorization(f,args.commit,args.freeze_sha256), 'Exact Gate 35 approval required')


def archived_control(f, deep=False):
    c = f['control']
    batch = Path(c['root'])
    v = read(check(batch/'verification.json',c['verification']))
    require(v['status']=='complete' and v['phase']=='verify' and all(v[k]==i for k,i in c['identity'].items()),
            'Detached Gate 34 verification')
    for name,i in c['host_records'].items():
        check(batch/name,i)
    for name,i in c['analysis'].items():
        require(v['results'][name]==i, 'Missing Gate 34 analysis admission')
        check(batch/'comparison'/name,i)
    for name,i in c['receipts'].items():
        check(batch/name,i)
    old = read(batch/'comparison/analysis.json')
    for arm in ('original','continuous'):
        a = old['arms'][arm]
        for suffix,key in (('train','native_train'),('extract','native_extract')):
            require(a[key]==c['receipts'][f'{arm}-{suffix}/receipt.json'], 'Detached control arm receipt')
        check(batch/f'{arm}-extract/candidate.ply',a['mesh'])
    g = train.control_receipt(batch/'original-train/receipt.json',c)
    require(c['receipt']==c['receipts']['original-train/receipt.json']
            and g['work']==f['work']['geometry_train'] and g['validation_calls']==150
            and g['scheduler']['end_iter']==f['scheduler_end']
            and len(g['probes'])==len(train.prefix.PROBES)
            and all(r['terms']['curvature']['weight']==.001 for r in g['probes']),
            'Detached Gate 34 common-control settings')
    for step, row in g['snapshots'].items():
        check(batch/'original-train'/f'snapshot-{int(step):04d}.npz',row['identity'])
    check(batch/'original-train'/train.legacy.LEDGER,g['stability_ledger'])
    for name,i in g['continuation'].items():
        check(batch/'original-train'/name,i)
    if deep:
        from experiments.analyze_bear_screen_gate34 import read_sidecars
        read_sidecars(batch/'original-train',g)
    return batch,g,old


def host_inputs(f):
    # Reuse admitted acquisition and scan gates. The numeric Gate 34 A receipt replaces both older prefix witnesses.
    archived = screen.plan(PARENT_SHA)
    full_inputs = FunctionType(full.host_inputs.__code__,dict(full.host_inputs.__globals__,train=SimpleNamespace(ARMS=())))
    full_inputs(full.plan(screen.PARENT_SHA))
    require(archived['acquisition_manifest']==f['acquisition_manifest'],'Detached Gate 35 acquisition')
    for name,i in f['host_sources'].items():
        check(ROOT/name,i)
    archived_control(f)
    require(disk_usage(Path(f['output']).parent).free>=f['resources']['free_bytes'],'Insufficient Gate 35 storage')


def stage(f,batch):
    sources_only = SimpleNamespace(ARMS=())
    stage_sources = FunctionType(full.stage.__code__,dict(full.stage.__globals__,FREEZE=FREEZE,train=sources_only))
    stage_sources(f,batch)
    control,_g,_analysis = archived_control(f)
    for arm in train.ARMS:
        mount = batch/f'{arm}-prefix-input'
        mount.mkdir()
        path = mount/'receipt.json'
        copyfile(control/'original-train/receipt.json',path)
        check(path,f['control']['receipt'])


def native(f,args):
    from experiments import bear_gate31_native as body

    approval(f,args,Path('/authorization.json'))
    ns = dict(vars(body),STOP=train.screen.STOP)
    exec(compile(screen.extraction_source(),'gate35-endpoint','exec'),ns)
    scoped = FunctionType(full.native.__code__,dict(full.native.__globals__, approval=approval,train=train))
    with patch.object(body,'geometry_endpoint',ns['geometry_endpoint']):
        scoped(dict(f,prefix={arm:f['control'] for arm in train.ARMS}),args)


def main():
    source = replace(inspect.getsource(full.main), (
        ('from experiments.analyze_bear_full_endpoint_gate34 import verify',
         'from experiments.analyze_bear_regularization_gate35 import verify'),
        ('Clean exact Gate 34','Clean exact Gate 35'),('Gate 34 output already consumed','Gate 35 output already consumed'),
    ))
    ns = dict(vars(full), plan=plan, approval=approval, host_inputs=host_inputs, stage=stage, native=native,
              FREEZE=FREEZE, PHASES=PHASES, __doc__=__doc__)
    exec(compile(source,'gate35-dispatch','exec'),ns)
    return ns['main']()


if __name__=='__main__':
    main()
