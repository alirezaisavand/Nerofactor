"""Verify one acquisition-bound first-1k freeze and dispatch six independent arms."""
import argparse
import hashlib
import os
from pathlib import Path
from shutil import copyfile, disk_usage
from subprocess import check_output
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from benchmarks.bell_nero_gate29 import check, read
from experiments import bear_gate31 as parent
from experiments import bear_initialization_gate32_train as study
from infrastructure.signatures import require
from infrastructure.stage_sources import PINS, ROOT, baseline, digest

PROTOCOL = 'bear-initialization-gate32-v1'
FREEZE = 'docs/protocols/BEAR_INITIALIZATION_GATE32_V1.freeze.json'

if __name__=='__mp_main__':
    from infrastructure.bell_geometry_workers_v2 import bootstrap_geometry_worker
    bootstrap_geometry_worker()


def plan(sha):
    require(digest(ROOT/FREEZE)==sha, 'Detached Gate 32 freeze')
    plan = read(ROOT/FREEZE)
    require(plan['protocol']==PROTOCOL and plan['scientific_sources']==PINS
            and plan['arms']==list(study.CELLS) and plan['factor_levels']=={k:list(v) for k,v in study.CELLS.items()}
            and plan['probes']==list(study.PROBES) and plan['snapshots']==list(study.SNAPSHOTS)
            and plan['completed_updates']==study.STEPS and plan['sphere_status']=='not_admitted'
            and plan['generated_runner_sha256']==hashlib.sha256(study.generated_runner().encode()).hexdigest(),
            'Detached Gate 32 experiment definitions')
    for name, entry in plan['native_sources'].items():
        check(ROOT/name,entry)
    return plan


def authorization(f, commit, sha):
    return dict(approved=True, protocol=PROTOCOL, commit=commit, freeze_sha256=sha,
                output=f['output'], image=f['bear']['image'], geometry_source=PINS['geometry'],
                parent_acquisition=f['bear']['acquisition_manifest'], scan=f['bear']['reference'],
                arm_order=f['arms'], factor_levels=f['factor_levels'], snapshots=f['snapshots'], probes=f['probes'],
                seed=6033, native_work_per_arm=f['native_work_per_arm'],
                study_work_per_arm=f['study_work_per_arm'], offline=f['offline'],
                resources=f['resources'], checkpoint_reads={arm:[1000] for arm in f['arms']},
                launches=1, retries=0, historical_checkpoint_reads=0, material_updates=0,
                independent_rendering=0)


def approval(f,args,path):
    require(path==path.resolve() and digest(path)==args.authorization_sha256
            and read(path)==authorization(f,args.commit,args.freeze_sha256),'Exact Gate 32 approval required')


def identities(f,args,arm):
    return dict(protocol=PROTOCOL, commit=args.commit, freeze_sha256=args.freeze_sha256,
                authorization_sha256=args.authorization_sha256,study_arm=arm)


def common_checks(f):
    bear=f['bear']
    import json

    py=f['cpu_interpreter']
    actual=json.loads(check_output([py,'-B','-c',
        'import json,sys; from importlib.metadata import version; print(json.dumps({k:version(k) for k in sys.argv[1:]}))',
        *f['cpu_runtime']],text=True))
    require(actual==f['cpu_runtime'],'Detached Gate 32 CPU scoring environment')
    for label in ('parent_protocol','gate31_training_receipt','launcher'):
        entry=f[label]
        check(ROOT/entry['path'],entry['identity'])
    acquisition=Path(bear['acquisition_root'])
    m=read(check(Path(bear['acquisition_manifest_path']),bear['acquisition_manifest']))
    require(m['files']==bear['acquisition_files'] and m['split']==bear['split'],'Gate 32 Bear acquisition identity changed')
    parent.check_mask_admission(bear,m)
    parent.staged_members(acquisition,m['files'],parent.TRAIN_ROLES,bear['split'])
    baseline('geometry',PINS['geometry'])
    for name, entry in bear['jit_cache'].items():
        p=check(Path(bear['jit_cache_root'])/name,entry)
        require(p.stat().st_mtime_ns==bear['jit_cache_mtime_ns'][name],'Gate 32 JIT timestamp changed')
    check(Path(bear['reference_path']),bear['reference'])
    check(Path(bear['held_calibration']),bear['held_calibration_identity'])
    c=f['scan_witnesses']
    for name, entry in c['files'].items():
        check(Path(c['root'])/name,entry)
    check(ROOT/f['sphere_audit']['path'],f['sphere_audit']['identity'])
    check(ROOT/f['scan_region_audit']['path'],f['scan_region_audit']['identity'])
    require(disk_usage(Path(f['output']).parent).free>=f['resources']['free_bytes'],'Insufficient Gate 32 storage')


def stage(f,batch):
    destination=batch/'runtime-source'
    destination.mkdir()
    for name in (*f['native_sources'],FREEZE):
        src=ROOT/name
        dst=destination/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        copyfile(src,dst)
        require(digest(src)==digest(dst),'Detached native source staging')


def native(f,args):
    from experiments import bear_gate31_native as body
    from experiments.bell_illumination_reference_gate15 import validate_runtime

    approval(f,args,Path('/authorization.json'))
    validate_runtime((Path('/inputs/training'),Path('/inputs/jit'),Path('/authorization.json')))
    arm=args.phase
    require(arm in study.CELLS,'Unauthorized arm')
    args.phase='geometry_train'
    # Reuse the accepted JIT, worker, runtime, receipt and owned-checkpoint lifecycle.
    plan=dict(f['bear'], protocol=PROTOCOL, resources=f['resources'],
              generated_trainer_SHA256={'generated_runner':f['generated_runner_sha256']},
              work={'geometry_train':f['native_work_per_arm']},initial_state_sha256=f['initial_state_sha256'])
    def bind(out,source,inner,report,torch,cfg,budget,progress):
        work=f['study_work_per_arm']
        report.update(identities(f,args,arm), factors=f['factor_levels'][arm],study_work=dict.fromkeys(work,0))
        def charge(name,n):
            counters=report['study_work']
            require(0<=n<=work[name]-counters[name],'Gate 32 workload cap: '+name)
            counters[name]+=n
        study.run(out,source,inner,report,torch,cfg,budget,progress,arm,charge)
        require(all(report['study_work'][k]==v for k,v in work.items() if k!='diagnostic_reverse_sweeps'),
                'Incomplete Gate 32 workload')
    with patch.object(body,'run_geometry',bind), patch.object(body,'geometry_train',study.generated_runner):
        parent.native(plan,args,authorize=lambda _,a,path:approval(f,a,path))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','stage','verify',*study.CELLS))
    for key in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+key,required=True)
    parser.add_argument('--authorization',type=Path)
    args=parser.parse_args()
    f=plan(args.freeze_sha256)
    if args.phase in study.CELLS:
        native(f,args)
        return
    batch=Path(f['output'])
    approval(f,args,args.authorization or batch/'authorization.json')
    require(check_output(['git','rev-parse','HEAD'],text=True).strip()==args.commit
            and not check_output(['git','status','--porcelain']),'Gate 32 requires clean exact source')
    if args.phase=='preflight':
        require(not os.path.lexists(batch),'Gate 32 output already consumed')
        common_checks(f)
        for v in (batch,f['bear']['image'],f['bear']['acquisition_root'],f['bear']['jit_cache_root'],
                  f['resources']['batch_seconds'],f['resources']['geometry_train_outer_seconds'],
                  f['resources']['geometry_train_inner_seconds'],f['resources']['verify_seconds'],*f['arms']):
            print(v)
        return
    require(digest(batch/'freeze.json')==args.freeze_sha256,'Detached Gate 32 host staging')
    if args.phase=='stage':
        stage(f,batch)
    else:
        from importlib.metadata import version
        from experiments.analyze_bear_initialization_gate32 import verify
        require({n:version(n) for n in f['cpu_runtime']}==f['cpu_runtime']
                and (batch/'image-id.txt').read_text().strip()==f['bear']['image'],'Detached CPU environment or native image')
        verify(f,args,batch)


if __name__=='__main__':
    main()
