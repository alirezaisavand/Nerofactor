"""Authorize and dispatch the conditional Bear 100k material continuation."""
import argparse
import json
import os
from pathlib import Path
from shutil import copyfile, disk_usage
from subprocess import check_output
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from benchmarks.bell_nero_gate29 import check, item, read, write
from experiments import bear_gate31_material_continuation as archived
from experiments import prepare_bear_material_100k as resume
from infrastructure.signatures import require
from infrastructure.stage_sources import ROOT, PINS, baseline, digest

PROTOCOL = 'bear-practical-material-extension-100k-v1'
FREEZE = 'docs/protocols/BEAR_MATERIAL_EXTENSION_100K_V1.freeze.json'
PHASES = ('replay','continuation','held')
PARENT_META = 'docs/results/publication_gate32/bear-material-100k-preparation/parent-metadata.json'


def plan(path, sha):
    require(path==ROOT/FREEZE and digest(path)==sha, 'Foreign Bear 100k freeze')
    spec = read(path)
    for name, identity in spec['sources'].items():
        check(ROOT/name, identity)
    proposal = spec['extension']
    parent = read(ROOT/archived.FREEZE)
    boundary = read(ROOT/PARENT_META)
    require(spec['protocol']==proposal['protocol']==PROTOCOL
            and spec['output']==proposal['candidate_output']
            and spec['parent_freeze_sha256']==digest(ROOT/archived.FREEZE)==proposal['original']['freeze_sha256']
            and proposal['original']['evidence']==item(ROOT/PARENT_META)
            and proposal['image']==parent['image'] and proposal['backend']==parent['backend']
            and proposal['seed']==parent['seed']==resume.SEED and proposal['scientific_sources']==PINS
            and proposal['original']['geometry']==parent['parent']
            and proposal['fitting_pool']==parent['parent']['pool']==resume.POOL
            and proposal['batch_size']==resume.BATCH and proposal['retries']==0
            and proposal['replay']['iterations']==list(resume.REPLAY)
            and proposal['continuation']['iterations']==[resume.FIRST,resume.END]
            and proposal['continuation']['endpoints']==list(resume.ENDPOINTS)
            and proposal['replay']['cap']==resume.workload(*resume.REPLAY,())
            and proposal['continuation']['cap']==resume.workload(resume.FIRST,resume.END,resume.ENDPOINTS)
            and proposal['replay']['photometric_index_sha256']==boundary['replay_observation_sha256']
            and proposal['continuation']['photometric_index_sha256']==boundary['suffix_observation_sha256']
            and proposal['held']['work']==boundary['held_route_work']
            and boundary['original_batch']==str(resume.ORIGINAL_BATCH)
            and boundary['parent_verifier']==proposal['original']['verification'],
            'Detached Bear 100k scientific proposal')
    for phase,step in zip(PHASES[:2],(resume.REPLAY[0],resume.FIRST)):
        entry=proposal[phase]
        require(entry['archived_pth']==f'checkpoint-{step:05d}.pth'
                and entry['archived_identity']==boundary['artifacts'][entry['archived_pth']],
                'Detached Bear historical checkpoint declaration')
    require(proposal['checkpoint_reads']==dict(archived_replay=[8000],archived_continuation=[10000],
            newly_owned_roundtrips=list(resume.ENDPOINTS),newly_owned_held=[resume.END],total=8),
            'Detached Bear 100k checkpoint allowance')
    limits=proposal['resources']
    resources=dict(parent['resources'],material_allocator=limits['cuda_allocator'],
                   native_output_bytes=limits['output_bytes_per_native_phase'],
                   **{p+'_inner_seconds':limits[p+'_inner_seconds'] for p in PHASES if p!='held'})
    resources['held_inner_seconds']=limits['held_inner_seconds']
    return dict(parent, **{k:v for k,v in spec.items() if k not in parent}, protocol=PROTOCOL,
                output=spec['output'], resources=resources, freeze_path=FREEZE, sources=spec['sources'],
                generated_trainer_SHA256=spec['generated_trainer_SHA256'],
                boundary=boundary, phase_work={p:proposal[p]['cap' if p!='held' else 'work'] for p in PHASES})


def authorization(f, commit, sha):
    e=f['extension']
    return dict(approved=True,commit=commit,protocol=PROTOCOL,freeze_sha256=sha,output=f['output'],
                image=f['image'],backend=f['backend'],scientific_sources=f['scientific_sources'],
                parent_material=f['archived_identity'],parent_verification=e['original']['verification'],
                receiving_mesh=f['parent']['mesh'],researcher_admitted_dataset=True,
                benchmark_generation_sha256=f['acquisition_manifest']['sha256'],
                seed=e['seed'],ordered_phases=['replay','admit-replay','continuation','held','verify'],
                replay=e['replay'],continuation=e['continuation'],held=e['held'],
                checkpoint_reads=e['checkpoint_reads'],resources=e['resources'],
                launches=1,retries=0,new_compatibility_renders=0,geometry_updates=0)


def approval(f, args, path):
    require(path.resolve()==path and digest(path)==args.authorization_sha256
            and read(path)==authorization(f,args.commit,args.freeze_sha256),
            'Exact Bear 100k execution authorization required')


def archive_inputs(f):
    """Authenticate selected original admission and scoring records without opening any checkpoint."""
    source=resume.ORIGINAL_BATCH
    identity=f['archived_identity']
    check(source/'freeze.json',f['archived_host']['freeze.json'])
    check(source/'authorization.json',f['archived_host']['authorization.json'])
    for name in ('host-exit-code.txt','material-exit-code.txt','held-exit-code.txt','verify-exit-code.txt'):
        require(check(source/name,f['archived_host'][name]).read_text().strip()=='0',
                'Incomplete Bear V3 lifecycle')
    verify=read(check(source/'verification.json',f['boundary']['parent_verifier']))
    require(verify['status']=='complete' and verify['material_executed']
            and all(verify[k]==v for k,v in identity.items()), 'Detached Bear V3 offline verification')
    parent=source/'material/Final-Ambient-Joint'
    recovery=read(check(parent/'recovery.json',f['boundary']['artifacts']['recovery.json']))
    require(all(recovery[k]==v for k,v in identity.items()) and recovery['optimizer_returns']==resume.FIRST
            and recovery['scientific_work_complete'] and recovery['cleanup_verified']
            and recovery['diffuse_white_in_objective'] and recovery['policy']['diffuse_white_prior']==.01
            and recovery['initial']==read(check(parent/'initial.json',f['boundary']['artifacts']['initial.json'])),
            'Detached Bear V3 material initialization or endpoint')
    for name, expected in f['archived_compatibility'].items():
        require(verify['artifacts']['compatibility/public/'+name]==expected, 'Detached compatibility admission')
        check(source/'compatibility/public'/name, expected)
    return verify,recovery


def stage_source(f,batch):
    root=batch/'runtime-source'
    root.mkdir()
    for name in (*f['sources'],FREEZE):
        dest=root/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        copyfile(ROOT/name,dest)
        check(dest,item(ROOT/name) if name==FREEZE else f['sources'][name])


def preflight(f,args,batch):
    if args.created_output:
        require(batch.is_dir() and not batch.is_symlink()
                and {p.name for p in batch.iterdir()}<={'authorization.json','freeze.json','host-console.txt','tmux-server.pid'}
                and digest(batch/'freeze.json')==args.freeze_sha256,'Bear 100k output already used')
    else:
        require(not os.path.lexists(batch),'Fresh Bear 100k output required')
    require(disk_usage(batch.parent).free>=f['extension']['resources']['free_bytes_min'],'Bear continuation storage')
    for name in ('base','ambient'):
        check(Path(f['initial_root'])/(name+'.json'),f['initial'][name])
    baseline('material',PINS['material'])
    # The historical checkpoints are checked only inside their own read windows.
    archive_inputs(f)
    versions=check_output([f['cpu_interpreter'],'-B','-c',
        'import json,sys; from importlib.metadata import version; print(json.dumps({k:version(k) for k in sys.argv[1:]}))',
        *sorted(f['cpu_runtime'])],text=True)
    require(json.loads(versions)==f['cpu_runtime'],'Detached Bear file-only interpreter')
    resources=f['extension']['resources']
    source=resume.ORIGINAL_BATCH
    held=Path(f['parent']['geometry_audit'])/'held-input'
    receiving=Path(f['parent']['batch'])/'geometry_extract/receiving'
    print(batch,f['image'],receiving,f['initial_root'],held,source,resources['overall_seconds'],
          *(resources[p+suffix] for p in PHASES for suffix in ('_outer_seconds','_inner_seconds')),
          resources['verification_seconds'],f['cpu_interpreter'],sep='\n')


def check_replay_admission(f,args,path):
    from experiments.bear_gate31 import identity
    record=read(path)
    require(all(record.get(k)==v for k,v in identity(f,args,'admit-replay').items())
            and record['passed'] and record['archived_step']==resume.REPLAY[0]
            and record['archived_checkpoint']==f['extension']['replay']['archived_identity']
            and record['indices']==f['extension']['replay']['photometric_index_sha256']
            and record['steps']==list(range(*resume.REPLAY)) and record['owned_checkpoint_reads']==0
            and record['archive_checkpoint_reads']==1, 'Mandatory Bear replay admission required')
    return record


def stage_held(f,args,batch):
    from experiments.analyze_bear_gate31 import phase
    from experiments.bear_gate31 import HELD_MASK_ROLE, identity
    from experiments.prepare_bear_gate31 import staged_members
    from experiments.analyze_bear_material_100k import verify_fit

    check_replay_admission(f,args,batch/'replay-admission.json')
    receipt=phase(f,args,batch,'continuation')
    verify_fit(f,args,batch,'continuation',receipt,verify_ledgers=False)
    archived_held=read(check(resume.ORIGINAL_BATCH/'held-manifest.json', f['archived_host']['held-manifest.json']))
    require(archived_held['mask_role']==HELD_MASK_ROLE
            and all(archived_held[k]==v for k,v in f['archived_identity'].items()),
            'Detached archived Bear held manifest')
    root=Path(f['parent']['geometry_audit'])/'held-input'
    staged_members(root,archived_held['files'],('held_view_nvs',),f['split'])
    write(batch/'held-manifest.json',dict(identity(f,args,'held-input'),files=archived_held['files'],
                                         mask_role=HELD_MASK_ROLE))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=(*PHASES,'preflight','stage-source','admit-replay','stage-held','verify'))
    for key in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+key,required=True)
    parser.add_argument('--authorization',type=Path)
    parser.add_argument('--created-output',action='store_true')
    args=parser.parse_args()
    f=plan(ROOT/FREEZE,args.freeze_sha256)
    if args.phase in PHASES:
        from experiments.bear_material_100k_native import native
        native(f,args,approval)
        return
    batch=Path(f['output'])
    approval(f,args,args.authorization or batch/'authorization.json')
    require(check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==args.commit
            and not check_output(['git','status','--porcelain'],cwd=ROOT),'Clean approved Bear 100k commit required')
    if args.phase=='preflight':
        preflight(f,args,batch)
        return
    require(digest(batch/'freeze.json')==args.freeze_sha256,'Detached host Bear 100k freeze')
    if args.phase=='stage-source':
        stage_source(f,batch)
    elif args.phase=='stage-held':
        stage_held(f,args,batch)
    else:
        from experiments.analyze_bear_material_100k import admit_replay, verify
        (admit_replay if args.phase=='admit-replay' else verify)(f,args,batch)


if __name__=='__main__':
    main()
