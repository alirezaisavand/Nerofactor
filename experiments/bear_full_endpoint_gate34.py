"""Seal and run two fresh Bear full-endpoint G histories, then score saved geometry."""
import argparse
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
from shutil import copyfile, disk_usage
from subprocess import check_output
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from benchmarks.bell_nero_gate29 import check, item, read
from experiments import bear_gate31 as parent
from experiments import bear_full_endpoint_gate34_train as train
from infrastructure.signatures import require
from infrastructure.stage_sources import ROOT, PINS, baseline, digest

PROTOCOL = 'bear-full-endpoint-gate34-v1'
FREEZE = 'docs/protocols/BEAR_FULL_ENDPOINT_GATE34_V1.freeze.json'
PHASES = tuple(f'{arm}-{name}' for arm in train.ARMS for name in ('train','extract'))
PREFIX_FILES = ('receipt.json','stability-activation.jsonl',*(f'snapshot-{s:04d}.npz' for s in train.prefix.SNAPSHOTS))
SCAN_CAMERAS = (5,15,25,35,45,55,65,75,85,95)
OFFLINE = dict(held_primary_rays=3932160, surface_samples_per_mesh=250000,
               distance_queries=1000000, tray_profile_rays=71688)
REGIONAL = dict(x_mm=list(range(14,423,4)), y_mm=list(range(-250,443,4)), origin_z=1.25,
                x_sections_mm=[78,150,222,294,366],y_sections_mm=[-150,-50,50,150,250,350],
                relief_radius_cells=2)

if __name__=='__mp_main__':
    from infrastructure.bell_geometry_workers_v2 import bootstrap_geometry_worker
    bootstrap_geometry_worker()


def fingerprint(source):
    return hashlib.sha256(source().encode()).hexdigest()


def plan(sha):
    path=ROOT/FREEZE
    require(digest(path)==sha,'Detached Gate 34 freeze digest')
    f=read(path)
    require(f['protocol']==PROTOCOL and f['scientific_sources']==PINS
            and f['phase_order']==list(PHASES) and f['arms']==list(train.ARMS)
            and f['updates_per_arm']==300000 and f['geometry_checkpoints']==list(train.parent.G_KEEP)
            and f['generated_trainer_SHA256']=={'geometry_train':fingerprint(train.geometry_train),
                                                 'native_binding':fingerprint(train.native_binding)}
            and f['prefix_tolerance']=={k:list(v) for k,v in train.TOLERANCE.items()}
            and f['offline']==OFFLINE and f['regional']==REGIONAL
            and len(REGIONAL['x_mm'])*len(REGIONAL['y_mm'])*4==OFFLINE['tray_profile_rays']
            and f['work']['geometry_train']['training_rays']==300000*512
            and all(set(p['files'])==set(PREFIX_FILES) for p in f['prefix'].values())
            and set(f['prefix'])==set(train.ARMS),'Detached Gate 34 scientific or work definition')
    for name, identity in f['native_sources'].items():
        check(ROOT/name,identity)
    return f


def authorization(f,commit,sha):
    return dict(approved=True,protocol=PROTOCOL,commit=commit,freeze_sha256=sha,
                output=f['output'],image=f['image'],geometry_source=PINS['geometry'],seed=6033,
                acquisition=f['acquisition_manifest'],reference_scan=f['reference'],
                archived_prefixes=f['prefix'],gate31_reference=f['context'],
                phase_order=f['phase_order']+['verify'],arms=f['arms'],updates_per_arm=300000,
                initial_mask=.1,stability=3,continuous_inner_denominator=1.001,
                checkpoints=f['geometry_checkpoints'],owned_cpu_checkpoint_reads={
                    p:[1000] if p.endswith('-train') else [300000] for p in PHASES},
                work=f['work'],prefix_work=f['prefix_work'],prefix_tolerance=f['prefix_tolerance'],
                resources=f['resources'],offline=f['offline'],regional=f['regional'],
                launches=1,retries=0,historical_checkpoint_reads=0,material_updates=0,
                independent_rendering=0,segmentation_inferences=0)


def approval(f,args,path):
    require(path==path.resolve() and digest(path)==args.authorization_sha256
            and read(path)==authorization(f,args.commit,args.freeze_sha256),'Exact Gate 34 approval required')


def prefix_inputs(f,arm):
    row=f['prefix'][arm]
    batch=Path(row['root'])
    v=read(check(batch/'verification.json',row['verification']))
    roots=v['origins']
    key='m01-s3'
    require(v['status']=='complete'
            and any(x['identity']==row['identity'] and x['root']==str(batch) for x in roots.values())
            and v['stability_ledgers'][key]==row['files']['stability-activation.jsonl']
            and all(v['verified'][f'{key}/{n}']==i for n,i in row['files'].items() if n!='stability-activation.jsonl')
            and all((batch/n).read_text().strip()=='0' for n in ('host-exit-code.txt','verify-exit-code.txt',f'{key}-exit-code.txt'))
            and (batch/f'{key}-container-absent.txt').read_text().strip()=='absent',
            'Unverified Gate 34 archived prefix')
    root=batch/key
    for name,identity in row['files'].items():
        check(root/name,identity)
    r=read(root/'receipt.json')
    require(all(r[k]==v for k,v in row['identity'].items()) and r['factors']==[.1,3]
            and r['status']=='complete' and r['adam_returns']==1000 and r['step_1000_gate']['passed']
            and r['cleanup_verified'] and r['initial_state_sha256']==f['initial_state_sha256'],
            'Detached Gate 34 archived numeric prefix')
    return root


def context_inputs(f):
    c=f['context']
    verify=read(check(ROOT/c['verification']['path'],c['verification']['identity']))
    require(verify['status']=='complete_geometry_only'
            and verify['geometry_results']==c['results']['identity']
            and verify['receipts']['geometry_train']==c['training']['identity']
            and verify['receipts']['geometry_extract']==c['extraction']['identity'],
            'Detached Gate 31 geometry verification')
    root=Path(c['capture_root'])
    for name,identity in c['captures'].items():
        require(verify['artifacts'][name]==identity,'Detached Gate 31 saved geometry manifest')
        check(root/name,identity)
    for tag in ('results','training','extraction','validation'):
        check(ROOT/c[tag]['path'],c[tag]['identity'])
    extraction=read(ROOT/c['extraction']['path'])
    check(Path(c['mesh_path']),extraction['geometry']['mesh'])
    return root


def host_inputs(f):
    for name, identity in f['host_sources'].items():
        check(ROOT/name,identity)
    g=read(ROOT/f['parent_freeze'])
    for name in ('acquisition_files','acquisition_manifest','acquisition_root','acquisition_manifest_path',
                 'geometry_config','geometry_gate','image','split','mask_admission','mask_policy','reference',
                 'reference_path','jit_cache','jit_cache_mtime_ns','jit_cache_root','plugin','backend','domain',
                 'held_calibration','held_calibration_identity','cpu_interpreter','cpu_runtime'):
        require(g[name]==f[name],'Changed Gate 31 input: '+name)
    require(f['work']=={k:g['work'][k] for k in ('geometry_train','geometry_extract')},
            'Changed Gate 31 native work')
    for k,v in f['resources'].items():
        if k!='batch_seconds':
            require(v==g['resources'][k],'Changed Gate 31 resource cap: '+k)
    a=Path(f['acquisition_root'])
    manifest=read(check(Path(f['acquisition_manifest_path']),f['acquisition_manifest']))
    require(manifest['files']==f['acquisition_files'] and manifest['split']==f['split'],'Detached Bear staging manifest')
    parent.check_mask_admission(f,manifest)
    parent.staged_members(a,manifest['files'],parent.TRAIN_ROLES,f['split'])
    check(Path(f['domain']['path']),f['domain']['identity'])
    check(Path(f['held_calibration']),f['held_calibration_identity'])
    check(Path(f['reference_path']),f['reference'])
    for name,identity in f['jit_cache'].items():
        p=check(Path(f['jit_cache_root'])/name,identity)
        require(p.stat().st_mtime_ns==f['jit_cache_mtime_ns'][name],'Changed Bear JIT timestamp')
    baseline('geometry',PINS['geometry'])
    context_inputs(f)
    for arm in train.ARMS:
        prefix_inputs(f,arm)
    require(disk_usage(Path(f['output']).parent).free>=f['resources']['free_bytes'],'Insufficient Gate 34 storage')


def stage(f,batch):
    source=batch/'runtime-source'
    source.mkdir()
    for name in (*f['native_sources'],FREEZE):
        src=ROOT/name
        dst=source/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        copyfile(src,dst)
        check(dst,item(src) if name==FREEZE else f['native_sources'][name])
    for arm in train.ARMS:
        origin=prefix_inputs(f,arm)
        dest=batch/f'{arm}-prefix-input'
        dest.mkdir()
        for name,identity in f['prefix'][arm]['files'].items():
            copyfile(origin/name,dest/name)
            check(dest/name,identity)


def native(f,args):
    from experiments import bear_gate31_native as body
    from experiments.bell_illumination_reference_gate15 import validate_runtime

    approval(f,args,Path('/authorization.json'))
    arm,name=args.phase.split('-')
    active='geometry_train' if name=='train' else 'geometry_extract'
    inputs=(Path('/inputs/training'),Path('/inputs/jit'))
    if name=='train':
        inputs+=(Path('/inputs/prefix'),)
    else:
        inputs+=(Path('/inputs/G'),Path('/inputs/domain.npy'))
    validate_runtime(inputs)
    call=SimpleNamespace(**dict(vars(args),phase=active))
    f=dict(f,study_arm=arm,prefix_reference=f['prefix'][arm])
    endpoint=body.geometry_endpoint

    def extract(plan,args,report,torch,charge,budget,persist,source):
        g=read(Path('/inputs/G/receipt.json'))
        require(g['study_arm']==arm and g['prefix_gate']['passed']
                and g['prefix_gate']['archive']==f['prefix_reference']['identity'],
                'Endpoint is not from the approved Gate 34 arm')
        report['study_arm']=arm
        endpoint(plan,args,report,torch,charge,budget,persist,source)

    with patch.object(body,'run_geometry',train.run_geometry), patch.object(body,'geometry_train',train.geometry_train), \
         patch.object(body,'geometry_endpoint',extract):
        parent.native(f,call,authorize=lambda _,bound,path:approval(f,bound,path))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','stage','verify',*PHASES))
    for name in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--authorization',type=Path)
    args=parser.parse_args()
    f=plan(args.freeze_sha256)
    if args.phase in PHASES:
        native(f,args)
        return
    batch=Path(f['output'])
    approval(f,args,args.authorization or batch/'authorization.json')
    require(check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==args.commit
            and not check_output(['git','status','--porcelain'],cwd=ROOT),'Clean exact Gate 34 source required')
    require({k:version(k) for k in f['cpu_runtime']}==f['cpu_runtime']
            and sys.executable==f['cpu_interpreter'],'Detached Gate 34 host verifier runtime')
    if args.phase=='preflight':
        require(not os.path.lexists(batch),'Gate 34 output already consumed')
        host_inputs(f)
        r=f['resources']
        print('\n'.join(map(str,(batch,f['image'],f['acquisition_root'],f['jit_cache_root'],f['domain']['path'],
             r['batch_seconds'],r['geometry_train_outer_seconds'],r['geometry_train_inner_seconds'],
             r['geometry_extract_outer_seconds'],r['geometry_extract_inner_seconds'],r['verify_seconds']))))
        return
    check(batch/'freeze.json',item(ROOT/FREEZE))
    if args.phase=='stage':
        stage(f,batch)
    else:
        from experiments.analyze_bear_full_endpoint_gate34 import verify
        verify(f,args,batch)


if __name__=='__main__':
    main()
