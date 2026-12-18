"""Complete the unstarted endpoint extractions after file-only training admission."""
import argparse
import os
from pathlib import Path
import sys
from shutil import disk_usage
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import run_smoothcylinder_transfer as transfer
from experiments import run_sphere_nero_baseline as legacy
from infrastructure.signatures import require

g=transfer.g
ROOT=g.ROOT
ENTRY='experiments/recover_smoothcylinder_transfer.py'
LAUNCH='experiments/run_smoothcylinder_transfer_completion.sh'
FREEZE='docs/protocols/SMOOTHCYLINDER_NATIVE_TRANSFER_COMPLETION_V1.freeze.json'
PROTOCOL='smoothcylinder-native-transfer-completion-v1'
OUTPUT=Path('/home/isavand/paper/evidence/smoothcylinder-native-transfer-completion-v1-2173c174f14a42efab6d8f4c52328c93')
ADMISSION='docs/results/anisotropic_geometry/smoothcylinder-native-transfer-native-complete/offline-training-admission.json'
PHASES=('N-A/evaluate','T-A/evaluate','verify')
STEPS=(50000,150000,300000)


def original(f):
    plan=g.read(ROOT/transfer.FREEZE)
    require(g.digest(ROOT/transfer.FREEZE)==f['original']['freeze_sha256']
            and plan['output']==f['parent_root'],'Detached original Smoothcylinder freeze')
    return plan


def admission(f):
    record=g.read(g.check(ROOT/ADMISSION,f['offline_admission']))
    require(record['original']==f['original'] and record['root']==f['parent_root']
            and record['native_training_admitted'] and record['original_pair_exit_code']==1
            and not record['geometry_scored'],'Detached offline training admission')
    return record


def proposal():
    record=g.read(ROOT/ADMISSION)
    old=g.read(ROOT/transfer.FREEZE)
    parent=Path(record['root'])
    require(g.digest(parent/'freeze.json')==g.digest(ROOT/transfer.FREEZE)==record['original']['freeze_sha256'],
            'Detached original freeze')
    require(record['native_training_admitted'] and record['original_pair_exit_code']==1
            and not record['geometry_scored'],'No separate training admission')
    fixture='tests/test_smoothcylinder_transfer_completion.py'
    files=set(old['project_files'])|{ENTRY,LAUNCH,ADMISSION,fixture,transfer.FREEZE}
    result=dict(old,protocol=PROTOCOL,output=str(OUTPUT),ordered_phases=list(PHASES),
                original=record['original'],parent_root=str(parent),offline_admission=g.item(ROOT/ADMISSION),
                archived_work=old['work'],work=dict(updates=0,train_rays=0,validation_rays=0,
                    field_tiles=3*512,field_points=3*512**3,official_extractions=3,
                    shared_extractions=3,owned_cpu_loads=3),
                resources=dict(old['resources'],batch_watchdog_seconds=37200),
                project_files={name:g.item(ROOT/name) for name in sorted(files)})
    # No fitting worker or archived training job is part of this freeze.
    result.pop('training_code')
    return result


def authorization(f,commit,digest):
    return dict(approved=True,launches=1,retries=0,protocol=PROTOCOL,commit=commit,freeze_sha256=digest,
                output=f['output'],ordered_phases=f['ordered_phases'],image=f['image'],
                upstream_commit=f['upstream_commit'],acquisition_seal=f['acquisition_seal'],
                original=f['original'],offline_admission=f['offline_admission'],
                work_per_arm=f['work'],resources=f['resources'],scoring=f['scoring'],
                owned_checkpoint_steps_per_arm=list(STEPS),optimizer_updates=0,reference_renders=0,
                unauthorized_checkpoint_reads=0)


def approval(f,args,path):
    require(not path.is_symlink() and g.digest(path)==args.authorization_sha256
            and g.read(path)==authorization(f,args.commit,args.freeze_sha256),'Exact completion approval required')


def context(f,args,phase):
    return transfer.context(f,args,phase)


def load_plan(digest):
    f=g.read(ROOT/FREEZE)
    require(g.digest(ROOT/FREEZE)==digest and f['protocol']==PROTOCOL,'Completion freeze differs')
    for name,item in f['project_files'].items():
        g.check(ROOT/name,item)
    return f


def preflight(f):
    require(f==proposal() and not OUTPUT.exists() and not OUTPUT.is_symlink()
            and disk_usage(OUTPUT.parent).free>=2*f['resources']['phase_output_bytes'],
            'Fresh completion output or source differs')
    old=original(f)
    record=admission(f)
    parent=Path(f['parent_root'])
    for name,item in record['files'].items():
        g.check(parent/name,item)
    require(all(not (parent/arm/'evaluate').exists() for arm in transfer.ARMS),
            'Previously started extraction cannot enter this completion')
    old_args=SimpleNamespace(**f['original'])
    transfer.approval(old,old_args,parent/'authorization.json')
    g.shipped_official(f,root=parent/'official')
    for name,item in f['assets'].items():
        g.check(parent/'moments'/(name+'.npz'),{k:item[k] for k in ('bytes','sha256')})
    for name,item in f['jit_cache'].items():
        q=g.check(Path(f['jit_cache_root'])/name,item)
        require(q.stat().st_mtime_ns==f['jit_cache_mtime_ns'][name],'JIT timestamp differs')
    g.check(Path(f['outside_mask_path']),f['outside_mask'])
    g.check(Path(f['held_calibration']['path']),f['held_calibration']['identity'])
    for name,item in f['held_depth'].items():
        g.check(Path(f['input_root'])/name,item)


def admitted_training(f,args,train):
    record=admission(f)
    old=original(f)
    bound=SimpleNamespace(**f['original'],arm=args.arm)
    g.check(train/'training.json',record['measurements']['training'][args.arm])
    require(os.statvfs(train).f_flag&os.ST_RDONLY,'Archived training root must be read-only')
    # Authenticate the original identity, never substitute the continuation
    # commit or freeze into the historical training receipt.
    return transfer.finished(old,bound,train)


def extractor():
    from experiments import sphere_nero as sphere
    adapter=SimpleNamespace(configuration=transfer.configuration,parent=sphere.parent,extract=sphere.extract)
    namespace=SimpleNamespace(STEPS=STEPS,completed_training=admitted_training)
    return sphere.parent.bind_method(legacy.extract,[
        ('    from experiments import sphere_nero as adapter\n',''),
    ],adapter=adapter,b=namespace)


def extract(f,args,out,report,torch,budget,progress):
    require(args.phase=='evaluate','No optimizer dispatch in completion')
    with transfer.shader(f,args.arm):
        extractor()(f,args,out,report,torch,budget,progress)


def native_entry():
    from experiments import sphere_nero as sphere
    dispatch=SimpleNamespace(**{**vars(g),'approval':approval,'context':context})
    return sphere.parent.bind_method(legacy.native.native,[
        ("owned_checkpoint_read(torch,r):","owned_reads(torch,r,active):"),
        ("            if active=='train':\n                from experiments.bell_nero_gate29_train import run\n"
         "                run(f,args,out,r,torch,budget,progress,original)\n"
         "            else:\n                from experiments.bell_nero_gate29_evaluate import run\n"
         "                run(f,args,out,r,torch,budget,progress)",
         "            require(active=='evaluate','Completion permits only endpoint extraction')\n"
         "            extract(f,args,out,r,torch,budget,progress)"),
        ("r['checkpoint_loads']==1","r['checkpoint_loads']==3"),
    ],g=dispatch,owned_reads=legacy.owned_reads,extract=extract)


def mesh_loader():
    from experiments import score_sphere_nero as old, sphere_nero as sphere
    namespace=SimpleNamespace(ARMS=transfer.ARMS,STEPS=STEPS,context=context)
    return sphere.parent.bind_method(old.load_meshes,[
        ("        train=root/arm/'train'",
         "        train=Path(f['parent_root'])/arm/'train'\n"
         "        gate.check(train/'training.json',admission(f)['measurements']['training'][arm])"),
    ],b=namespace,admission=admission)


def verify(f,args,root):
    from experiments import smoothcylinder_depth_score as depth
    admission(f)
    for arm in transfer.ARMS:
        require((root/arm/'evaluate-exit-code.txt').read_text().strip()=='0'
                and (root/arm/'evaluate-container-absent.txt').read_text().strip()=='absent',
                'Incomplete continuation extraction')
    depth.score(f,args,root,mesh_loader())
    g.write(root/'verification-manifest.json',dict(original=f['original'],
            offline_admission=f['offline_admission'],score=g.item(root/'depth-verification.json'),
            figure=g.item(root/'depth-trajectory.png'),
            evaluations={a:g.item(root/a/'evaluate/evaluation.json') for a in transfer.ARMS}))


def launcher():
    body=transfer.launcher()
    changes=((transfer.ENTRY,ENTRY),(transfer.FREEZE,FREEZE),(transfer.LAUNCH,LAUNCH),
             ('SMOOTHCYLINDER_TRANSFER_AUTH','SMOOTHCYLINDER_COMPLETION_AUTH'),
             ('300600s','37200s'),
             ('src=$out/official','src='+str(transfer.OUTPUT/'official')),
             ('src=$out/moments','src='+str(transfer.OUTPUT/'moments')),
             ('src=$out/$arm/train','src='+str(transfer.OUTPUT)+'/$arm/train'))
    for old,new in changes:
        require(body.count(old)==(2 if old=='SMOOTHCYLINDER_TRANSFER_AUTH' else 1),
                'Completion launcher source differs: '+old)
        body=body.replace(old,new)
    start=body.index('launch T-A train ')
    end=body.index('cpu_phase() {',start)
    body=body[:start]+body[end:]
    require(body.count('cpu_phase pair 3600\n')==1,'Prior pair dispatch changed')
    body=body.replace('cpu_phase pair 3600\n','')
    require('launch T-A train' not in body and 'launch N-A train' not in body,'Training in completion launcher')
    return body


def main():
    if sys.argv[1:]==['launcher']:
        print(launcher(),end='')
        return
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','stage','evaluate','verify'))
    parser.add_argument('--arm',choices=transfer.ARMS)
    for key in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+key,required=True)
    parser.add_argument('--authorization',type=Path)
    args=parser.parse_args()
    f=load_plan(args.freeze_sha256)
    if args.phase=='evaluate':
        require(args.arm in transfer.ARMS,'Missing owned endpoint arm')
        native_entry()(f,args)
        return
    transfer.base.clean(args.commit)
    approval(f,args,args.authorization or OUTPUT/'authorization.json')
    if args.phase in ('preflight','stage'):
        if args.phase=='preflight':
            preflight(f)
        else:
            admission(f)
        for val in (OUTPUT,f['image'],Path(f['parent_root'])/'rgb',Path(f['parent_root'])/'rgb',
                    f['outside_mask_path'],f['jit_cache_root']):
            print(val)
    else:
        verify(f,args,OUTPUT)


if __name__=='__main__':
    main()
