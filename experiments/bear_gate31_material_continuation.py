"""Compatibility and material-only continuation of the completed Bear V2 geometry."""
import argparse
import os
from pathlib import Path
from shutil import copyfile, disk_usage
from subprocess import check_output
import sys
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from benchmarks.bell_nero_gate29 import check, item, read, write
from experiments import bear_gate31 as base
from infrastructure.signatures import require
from infrastructure.stage_sources import ROOT, PINS, baseline, digest

PROTOCOL='bear-practical-material-gate31-v3'
FREEZE='docs/protocols/BEAR_PRACTICAL_MATERIAL_GATE31_V3.freeze.json'
PHASES=('compatibility','material','held')
HOST_PHASES=('preflight','stage-source','stage-held','verify')


def plan(path,sha):
    require(path==ROOT/FREEZE and digest(path)==sha,'Foreign Bear continuation freeze')
    f=read(path)
    require(f['protocol']==PROTOCOL and f['freeze_path']==FREEZE and f['scientific_sources']==PINS
            and f['reference_freeze_sha256']==f['parent']['identity']['freeze_sha256'],
            'Detached Bear continuation plan')
    for name,value in f['sources'].items():
        check(ROOT/name,value)
    return f


def authorization(f,commit,sha):
    return dict(approved=True,protocol=PROTOCOL,commit=commit,freeze_sha256=sha,
                image=f['image'],backend=f['backend'],scientific_sources=f['scientific_sources'],
                output=f['output'],parent_geometry=f['parent']['identity'],
                geometry_verification_sha256=f['parent']['geometry_verification']['sha256'],
                geometry_admission_sha256=f['parent']['handoff']['sha256'],
                receiving_mesh_sha256=f['parent']['mesh']['sha256'],
                index_sha256=f['parent']['index_sha256'],seed=f['seed'],
                researcher_admitted_dataset=True,benchmark_generation_sha256=f['acquisition_manifest']['sha256'],
                ordered_phases=[*PHASES,'verify'],work=f['work'],exact_material_work=f['exact_material_work'],
                resources=f['resources'],owned_cpu_checkpoint_reads={'material':f['steps'],'held':[10000]},
                geometry_optimizer_updates=0,geometry_checkpoint_reads=0,launches=1,retries=0,
                historical_checkpoint_loads=0)


def approval(f,args,path):
    require(path.resolve()==path and digest(path)==args.authorization_sha256
            and read(path)==authorization(f,args.commit,args.freeze_sha256),
            'Exact Bear continuation approval required')


def parent_evidence(f):
    from benchmarks.bell_practical_joint_gate23 import work
    from experiments.analyze_bear_gate31 import phase
    from experiments.bear_gate31_native import handoff, numeric, panel_rows

    p=f['parent']
    root=Path(p['batch'])
    audit=Path(p['geometry_audit'])
    manifest=read(check(ROOT/p['manifest_path'],p['manifest']))
    inherited=p['identity']
    require(manifest['native_root']==str(root) and manifest['geometry_only_audit_root']==str(audit)
            and all(manifest[k]==v for k,v in inherited.items())
            and manifest['host']['host_exit']==1 and manifest['material_optimizer_updates']==0,
            'Detached parent execution manifest')
    files=manifest['native_artifacts']
    original=read(check(root/'freeze.json',files['freeze.json']))
    original_auth=check(root/'authorization.json',files['authorization.json'])
    args=SimpleNamespace(**inherited)
    require(digest(root/'freeze.json')==args.freeze_sha256 and original['output']==str(root)
            and original['protocol']==inherited['protocol'] and
            read(original_auth)==base.authorization(original,args.commit,args.freeze_sha256)
            and digest(original_auth)==args.authorization_sha256,
            'Parent freeze/authorization differs')
    require(all(f[k]==original[k] for k in ('image','backend','recipe','initial','initial_root','split','lights','seed',
                'steps','compatibility_panel','relighting_views','held_routes','mask_policy','acquisition_manifest'))
            and all(f['work'][k]==original['work'][k] for k in ('A_train','compatibility','held'))
            and all(f['resources'][k]==original['resources'][k] for k in f['resources'] if k!='batch_seconds')
            and f['generated_trainer_SHA256']['material_train']==original['generated_trainer_SHA256']['material_train'],
            'Continuation changes the frozen Bear scientific definitions or phase budgets')
    for role in ('geometry_train','geometry_extract','compatibility'):
        for name in (f'{role}/receipt.json',f'{role}-exit-code.txt',f'{role}-container-absent.txt'):
            check(root/name,files[name])
    g=phase(original,args,root,'geometry_train')
    x=phase(original,args,root,'geometry_extract')
    c=read(root/'compatibility/receipt.json')
    require(g['adam_returns']==300000 and x['SDF_gate']['passed'] and x['material_handoff']['eligible']
            and g['endpoint_checkpoint']==x['material_handoff']['checkpoint']==p['checkpoint']
            and x['geometry']['mesh']==p['mesh'] and
            (root/'compatibility-exit-code.txt').read_text().strip()=='1'
            and (root/'compatibility-container-absent.txt').read_text().strip()=='absent'
            and all(c[k]==v for k,v in base.identity(original,args,'compatibility').items())
            and c['status']=='failed' and c['error']==dict(type='KeyError',message="'compatibility_native'")
            and c['work']==dict.fromkeys(original['work']['compatibility'],0)
            and not (root/'material').exists() and not (root/'held').exists()
            and not (root/'verification.json').exists(),
            'Parent failure boundary or authenticated geometry differs')
    check(root/'host-exit-code.txt',files['host-exit-code.txt'])
    check(root/'geometry_train/checkpoints/model-step300000.pth',p['checkpoint'])
    verification=read(check(audit/'geometry-verification.json',p['geometry_verification']))
    require(verification['status']=='complete_geometry_only' and verification['original_host_exit']==1
            and not verification['original_frozen_verifier_ran'] and verification['geometry_results']==p['geometry_results']
            and all(verification[k]==v for k,v in inherited.items())
            and all(verification['receipts'][role]==files[f'{role}/receipt.json']
                    for role in ('geometry_train','geometry_extract','compatibility')), 'Detached parent geometry verification')
    results=read(check(audit/'geometry-results.json',p['geometry_results']))
    require(results['handoff']==x['material_handoff'],'Detached parent geometry results')
    receiving=root/'geometry_extract/receiving'
    a=handoff(f,args,receiving)
    cameras={str(camera) for _,camera in f['split']['train']}
    require(set(a['fit_counts'])==cameras and len(cameras)==86
            and a['pool']==sum(a['fit_counts'].values())==p['pool']
            and a['index_sha256']==p['index_sha256']
            and a['checkpoint']==p['checkpoint'] and a['mesh']==p['mesh']
            and a['validity_count']==p['validation_count']
            and a['compatibility_pixel_ids']==p['compatibility_pixel_ids']
            and set(a['files'])=={'mesh.ply',*(f'views/{i}.npz' for i in cameras|{'49'})},
            'Different Bear receiving mesh, panel or fitting inventory')
    v=numeric(receiving/'views/49.npz')
    panel_rows(v,p['compatibility_pixel_ids'])
    count=int(v['shader_valid'].sum())
    require(count==p['validation_count'] and work({'validation':count})==f['exact_material_work']
            and all(n<=f['work']['A_train'][key] for key,n in f['exact_material_work'].items()),
            'Detached validation and material work accounting')
    return a,verification,results


def stage_source(f,batch):
    """Give native workers source bytes and the approved freeze without the report images."""
    root=batch/'runtime-source'
    root.mkdir()
    names=(*f['sources'],FREEZE)
    for name in names:
        src=ROOT/name
        dst=root/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        copyfile(src,dst)
        check(dst,item(src) if name==FREEZE else f['sources'][name])
    require({p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}==set(names),
            'Foreign file in native Bear source snapshot')


def held_manifest(f,args,batch,verified_parent):
    from experiments.analyze_bear_gate31 import phase
    from experiments.prepare_bear_gate31 import staged_members
    material=phase(f,args,batch,'material')
    require(material['parent_geometry']==f['parent']['identity']
            and material['work']==f['exact_material_work'] and material['checkpoint_loads']==5,
            'Bear held input requires proven optimizer cleanup and completion')
    prefix='held-input/'
    files={name[len(prefix):]:v for name,v in verified_parent['artifacts'].items() if name.startswith(prefix)}
    root=Path(f['parent']['geometry_audit'])/prefix
    staged_members(root,files,('held_view_nvs',),f['split'])
    write(batch/'held-manifest.json',dict(base.identity(f,args,'held-input'),files=files,mask_role=base.HELD_MASK_ROLE))


def preflight(f,args,batch):
    if args.created_output:
        require(batch.is_dir() and not batch.is_symlink()
                and {p.name for p in batch.iterdir()}<={'authorization.json','freeze.json','host-console.txt','tmux-server.pid'}
                and digest(batch/'freeze.json')==args.freeze_sha256,'Bear continuation output is already consumed')
    else:
        require(not os.path.lexists(batch),'Fresh Bear continuation output required')
    require(disk_usage(batch.parent).free>=f['resources']['free_bytes'],'Frozen Bear free space requirement')
    parent_evidence(f)
    from experiments.bear_gate31_adapters import material_train
    base.check_generated(f,material_train)
    baseline('material',PINS['material'])
    for name in ('base','ambient'):
        check(Path(f['initial_root'])/(name+'.json'),f['initial'][name])
    versions=check_output([f['cpu_interpreter'],'-B','-c',
        'import sys, json; from importlib.metadata import version; print(json.dumps({x:version(x) for x in sys.argv[1:]}))',
        *sorted(f['cpu_runtime'])],text=True)
    import json
    require(json.loads(versions)==f['cpu_runtime'],'File-only Bear runtime differs')
    print(batch,f['image'],str(Path(f['parent']['batch'])/'geometry_extract/receiving'),f['initial_root'],
          str(Path(f['parent']['geometry_audit'])/'held-input'),sep='\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=(*HOST_PHASES,*PHASES))
    for name in ('commit','freeze-sha256','authorization-sha256'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--authorization',type=Path)
    p.add_argument('--created-output',action='store_true')
    args=p.parse_args()
    f=plan(ROOT/FREEZE,args.freeze_sha256)
    if args.phase in PHASES:
        base.native(f,args,authorize=approval)
        return
    batch=Path(f['output'])
    approval(f,args,args.authorization or batch/'authorization.json')
    require(check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==args.commit
            and not check_output(['git','status','--porcelain'],cwd=ROOT),'Clean approved Bear source required')
    if args.phase=='preflight':
        preflight(f,args,batch)
        return
    require(digest(batch/'freeze.json')==args.freeze_sha256,'Detached host continuation freeze')
    if args.phase=='stage-source':
        stage_source(f,batch)
        return
    a,v,result=parent_evidence(f)
    if args.phase=='stage-held':
        held_manifest(f,args,batch,v)
    else:
        from experiments.analyze_bear_gate31_material_continuation import verify
        verify(f,args,batch,a,v,result)


if __name__=='__main__':
    main()
