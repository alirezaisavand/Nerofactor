"""Bind the Bear freeze and run one isolated native phase or the file-only verifier."""
import argparse
import os
from hashlib import sha256
from pathlib import Path
import resource
import signal
from shutil import disk_usage
from subprocess import check_output
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from benchmarks.bell_nero_gate29 import check, item, read, write
from experiments.prepare_bear_gate31 import TRAIN_ROLES, staged_members
from infrastructure.signatures import require
from infrastructure.stage_sources import ROOT, PINS, baseline, digest

PROTOCOL='bear-practical-inverse-gate31-v2'
FREEZE='docs/protocols/BEAR_PRACTICAL_GATE31_V2.freeze.json'
WITHDRAWN_V1_SHA='e7b245a736ad13af9f7852d7446db83268dddd43f64b9ffaddc10d784e295d81'
HELD_MASK_ROLE='historical-alpha-photo-region'
PHASES=('geometry_train','geometry_extract','compatibility','material','held')


if __name__=='__mp_main__':
    from infrastructure.bell_geometry_workers_v2 import bootstrap_geometry_worker
    bootstrap_geometry_worker()


def plan(sha):
    require(sha!=WITHDRAWN_V1_SHA,'Gate 31 v1 alpha-mask admission was withdrawn')
    path=ROOT/FREEZE
    require(digest(path)==sha,'Detached Bear freeze digest')
    f=read(path)
    require(f['protocol']==PROTOCOL and f['scientific_sources']==PINS,'Foreign Bear protocol')
    for name,value in f['sources'].items():
        check(ROOT/name,value)
    return f


def authorization(f,commit,sha):
    return dict(approved=True,protocol=PROTOCOL,commit=commit,freeze_sha256=sha,
                image=f['image'],scientific_sources=f['scientific_sources'],output=f['output'],
                acquisition_manifest_sha256=f['acquisition_manifest']['sha256'],
                mask_policy=f['mask_policy'],mask_admission_sha256=f['mask_admission']['identity']['sha256'],
                evaluation_scan_sha256=f['reference']['sha256'],seed=6033,work=f['work'],resources=f['resources'],
                ordered_phases=list(PHASES)+['verify'],geometry_gate=f['geometry_gate'],
                researcher_admitted_dataset=True,benchmark_generation_sha256=f['acquisition_manifest']['sha256'],
                owned_cpu_checkpoint_reads={'geometry_train':[1000],'geometry_extract':[300000],
                    'material':f['steps'],'held':[10000]},
                launches=1,retries=0,historical_checkpoint_loads=0)


def approval(f,args,path):
    require(path.resolve()==path and digest(path)==args.authorization_sha256
            and read(path)==authorization(f,args.commit,args.freeze_sha256),'Exact Bear approval required')


def identity(f,args,phase):
    return dict(protocol=f['protocol'],phase=phase,commit=args.commit,freeze_sha256=args.freeze_sha256,
                authorization_sha256=args.authorization_sha256)


def check_mask_admission(f,manifest):
    binding=f['mask_admission']
    admission=read(check(ROOT/binding['path'],binding['identity']))
    require(admission['status']=='admitted_for_practical_binary_supervision'
            and admission['staged_manifest']==f['acquisition_manifest']
            and admission['mask_policy']==f['mask_policy']==manifest['mask_policy']
            and manifest['root']==f['acquisition_root']
            and admission['targeted_run']==manifest['targeted_run']
            and admission['original_seal']==manifest['original_seal']
            and admission['original_mask_gate']==manifest['original_mask_gate']
            and admission['unchanged_boundary_failure_ids']==manifest['unchanged_boundary_failure_ids']
            and admission['independent_region_views']==manifest['unchanged_independent_region_views']==12
            and admission['region_floors']==manifest['region_floors'],
            'Detached Bear practical binary-mask admission')
    rows={str(camera):(role,name) for role in TRAIN_ROLES for name,camera in f['split'][role]}
    masks=manifest['masks']
    targets=admission['selected_masks']
    require(set(rows)==set(masks) and len(rows)==87 and set(targets)=={'36','49'},
            'Unexpected admitted Bear camera inventory')
    for camera,(role,name) in rows.items():
        mask=masks[camera]
        key=f'{role}/mask/{Path(name).stem}.png'
        require(mask['role']==role and mask['file']==key and mask['prediction']==manifest['files'][key]
                and mask['rgb']==manifest['files'][f'{role}/rgb/{name}'],
                'Detached admitted Bear mask/RGB binding for camera '+camera)
        if camera in targets:
            require(mask['provenance']=='accepted targeted RGB-only SAM 2.1 prediction'
                    and mask['prediction']==targets[camera] and role=={'36':'train','49':'validation'}[camera],
                    'Detached targeted Bear mask for camera '+camera)
        else:
            require(role=='train' and mask['provenance']=='byte-identical sealed bidirectional SAM 2.1 prediction',
                    'Unexpected Bear fitting-mask provenance for camera '+camera)


def host_inputs(f):
    source=Path(f['acquisition_root'])
    manifest=read(check(Path(f['acquisition_manifest_path']),f['acquisition_manifest']))
    require(manifest['files']==f['acquisition_files'] and manifest['split']==f['split'],'Detached Bear staging manifest')
    check_mask_admission(f,manifest)
    staged_members(source,manifest['files'],TRAIN_ROLES,f['split'])
    check(Path(f['held_calibration']),f['held_calibration_identity'])
    from experiments.bear_gate31_adapters import geometry_train,material_train
    check_generated(f,geometry_train)
    check_generated(f,material_train)
    versions=check_output([f['cpu_interpreter'],'-B','-c',
        'import sys, json; from importlib.metadata import version; print(json.dumps({x:version(x) for x in sys.argv[1:]}))',
        *sorted(f['cpu_runtime'])],text=True)
    import json
    require(json.loads(versions)==f['cpu_runtime'],'File-only Bear runtime differs')
    check(Path(f['reference_path']),f['reference'])
    check(Path(f['domain']['path']),f['domain']['identity'])
    for name in ('base','ambient'):
        check(Path(f['initial_root'])/(name+'.json'),f['initial'][name])
    for name,value in f['jit_cache'].items():
        p=check(Path(f['jit_cache_root'])/name,value)
        require(p.stat().st_mtime_ns==f['jit_cache_mtime_ns'][name],'Bear JIT source timestamp changed')
    for stage,pin in PINS.items():
        baseline(stage,pin)


def check_generated(f,fn):
    require(sha256(fn().encode()).hexdigest()==f['generated_trainer_SHA256'][fn.__name__],
            'Generated Bear trainer differs from committed freeze')



def native(f,args,authorize=approval):
    import torch
    import torch.utils.cpp_extension
    import yaml
    from benchmarks.generate_bell_e11 import run_with_cleanup
    from experiments import bear_gate31_native as execution
    from experiments.bell_illumination_reference_gate15 import validate_runtime
    from experiments.bell_nero_gate29 import stage_jit_cache
    from infrastructure.stage_sources import activate, imported_sources
    from infrastructure.verified_ray_backend import load
    from importlib.metadata import version

    authorize(f,args,Path('/authorization.json'))
    active=args.phase
    out=Path('/outputs')
    require(out.is_dir() and not any(out.iterdir()),'Bear native output must be fresh')
    r=dict(identity(f,args,active),status='partial',cleanup_verified=False,mask_policy=f['mask_policy'])
    if 'parent' in f:
        r['parent_geometry']=f['parent']['identity']
    start=time.monotonic()
    limits=f['resources']
    work=f['work'].get('A_train' if active=='material' and 'parent' in f else active,{})
    counters=r['work']=dict.fromkeys(work,0)
    receipt=out/'receipt.json'

    def persist():
        temp=receipt.with_suffix('.next')
        temp.unlink(missing_ok=True)
        r['wall_seconds']=time.monotonic()-start
        write(temp,r)
        temp.replace(receipt)

    def budget(first=False):
        elapsed=time.monotonic()-start
        size=sum(p.stat().st_size for p in out.rglob('*') if p.is_file() and not p.is_symlink())
        require(elapsed<limits[active+'_inner_seconds'] and
                (not first or elapsed<limits['first_checkpoint_seconds']) and size<=limits['native_output_bytes'],
                'Bear phase time or output cap exceeded')
        r['output_bytes_at_check']=size

    def charge(key,amount):
        require(key in work and 0<=amount<=work[key]-counters[key],'Bear phase work cap: '+key)
        counters[key]+=amount

    def interrupted(signum,frame):
        raise InterruptedError('Bear phase interrupted by signal '+str(signum))

    signal.signal(signal.SIGINT,interrupted)
    signal.signal(signal.SIGTERM,interrupted)
    persist()
    try:
        inputs=(Path('/authorization.json'),)
        if 'parent' in f:
            inputs+=(execution.HANDOFF,)
        validate_runtime(inputs)
        require(sys.version_info[:2]==(3,8) and torch.__version__=='1.8.1+cu111' and torch.version.cuda=='11.1'
                and version('open3d')=='0.16.0' and version('nvdiffrast')=='0.3.3'
                and torch.cuda.is_available() and torch.cuda.device_count()==1
                and torch.cuda.get_device_name(0)==limits['device'],'Frozen Bear GPU runtime differs')
        torch.set_num_threads(4)
        torch.set_num_interop_threads(4)
        geometry=active.startswith('geometry')
        torch.cuda.set_per_process_memory_fraction(limits['geometry_allocator' if geometry else 'material_allocator'])
        r['runtime']=dict(device=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,
                          nvdiffrast=version('nvdiffrast'),open3d=version('open3d'))
        if active in ('geometry_extract','compatibility','held'):
            r['backend']=load('predicate_fp64',f['image'])
            require(r['backend']==f['backend'],'Detached corrected Bear tracer')
        if geometry:
            source,_=activate('geometry',PINS['geometry'])
            require(os.environ.get('TORCH_EXTENSIONS_DIR')==str(out/'torch_extensions'),'Foreign Bear JIT location')
            stage_jit_cache(f,Path('/inputs/jit'),out/'torch_extensions')
            r['cache_files_verified']=len(f['jit_cache'])
        elif active!='material':
            source,_=activate('material',PINS['material'])
            cwd=out/'workspace'
            cwd.mkdir()
            (cwd/'assets').symlink_to(source/'assets',target_is_directory=True)
            os.chdir(cwd)

        def execute():
            if active=='geometry_train':
                check_generated(f,execution.geometry_train)
                cfg=yaml.safe_load(check(source/'configs/shape/real/bear.yaml',f['geometry_config']).read_text())
                r.update(adam_returns=0,validation_calls=0,periodic_saves=0,best_saves=0,training_witnesses=[])
                execution.run_geometry(out,source,f,r,torch,cfg,budget,persist)
                charge('training_rays',512*r['adam_returns'])
                charge('training_final_sample_slots',512*160*r['adam_returns'])
                charge('validation_rays',256*192*r['validation_calls'])
                charge('validation_final_sample_slots',256*192*160*r['validation_calls'])
                require(counters==work,'Incomplete Bear G work inventory')
            elif active=='geometry_extract':
                execution.geometry_endpoint(f,args,r,torch,charge,budget,persist,source)
            elif active=='compatibility':
                execution.compatibility(f,args,r,torch,charge)
            elif active=='material':
                check_generated(f,execution.material_train)
                execution.material(f,args,r,torch)
                if 'parent' in f:
                    for key,count in r['exact_material_work'].items():
                        charge(key,count)
            else:
                execution.held(f,args,r,torch,charge,persist)

        run_with_cleanup(execute,torch)
        if geometry:
            check(out/'torch_extensions'/f['plugin'],f['jit_cache'][f['plugin']])
        if active!='material':
            r['scientific_imports']=imported_sources(source)
        require(sys.gettrace() is None and torch.tensor(0.).device.type=='cpu','Native cleanup incomplete')
        budget()
        r.update(cleanup_verified=True,status='complete',peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                 peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
    except BaseException as exc:
        r.update(status='failed',error=dict(type=type(exc).__name__,message=str(exc)))
        raise
    finally:
        persist()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','stage-held','verify',*PHASES))
    for name in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--authorization',type=Path)
    parser.add_argument('--created-output',action='store_true')
    args=parser.parse_args()
    f=plan(args.freeze_sha256)
    if args.phase in PHASES:
        native(f,args)
        return
    output=Path(f['output'])
    approval(f,args,args.authorization or output/'authorization.json')
    require(check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==args.commit
            and not check_output(['git','status','--porcelain'],cwd=ROOT),'Clean approved Bear source required')
    if args.phase=='preflight':
        exists=os.path.lexists(output)
        if args.created_output:
            require(output.is_dir() and not output.is_symlink() and
                    {p.name for p in output.iterdir()}<= {'authorization.json','freeze.json','host-console.txt','tmux-server.pid'},
                    'Bear host output is already consumed')
            check(output/'freeze.json',item(ROOT/FREEZE))
        else:
            require(not exists,'Bear output already exists')
        require(disk_usage(output.parent).free>=f['resources']['free_bytes'],
                'Fresh Bear output and frozen free storage required')
        host_inputs(f)
        print('\n'.join([f['output'],f['image'],f['acquisition_root'],f['jit_cache_root'],f['domain']['path'],f['initial_root']]))
    elif args.phase=='stage-held':
        from audits.bear_gate31 import data
        from experiments.prepare_bear_gate31 import stage
        require((output/'geometry_extract-container-absent.txt').is_file()
                and (not (output/'geometry_extract/receiving/handoff.json').exists()
                     or (output/'material-container-absent.txt').is_file()),
                'Held assets may only be staged after optimizer cleanup')
        if (output/'geometry_extract/receiving/handoff.json').exists():
            require(read(output/'material/receipt.json')['status']=='complete','Material phase is incomplete')
        p=check(Path(f['held_calibration']),f['held_calibration_identity'])
        inv=data()
        require(inv['split']==f['split'],'Detached held inventory')
        files=stage(output/'held-input',p.parent,inv,('held_view_nvs',))
        write(output/'held-manifest.json',dict(identity(f,args,'held-input'),files=files,mask_role=HELD_MASK_ROLE))
    else:
        from experiments.analyze_bear_gate31 import verify
        verify(f,args,output)


if __name__=='__main__':
    main()
