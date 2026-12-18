"""Source-bound Smoothcylinder N-A/T-A Stage-I adapter."""
import argparse
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
from shutil import copyfile, disk_usage
import sys
from subprocess import check_output
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from benchmarks import sphere_native_pilot as pilot, sphere_pair as pair
from experiments import run_sphere_nero_baseline as native, sphere_nero as sphere
from infrastructure.signatures import require

g=pilot.gate
base=pilot.baseline
base_context=base.context
ROOT=g.ROOT
FREEZE='docs/protocols/SMOOTHCYLINDER_NATIVE_TRANSFER_V1.freeze.json'
AUDIT='docs/results/anisotropic_geometry/transfer-stage2-preparation/smoothcylinder-audit.json'
PROTOCOL='smoothcylinder-native-transfer-v1'
OUTPUT=Path('/home/isavand/paper/evidence/smoothcylinder-native-transfer-v1-63e3dafeb71a43cb90ae623153a7018f')
ARMS=('N-A','T-A')
PHASES=('T-A/train','N-A/train','pair','N-A/evaluate','T-A/evaluate','verify')
ENTRY='experiments/run_smoothcylinder_transfer.py'
LAUNCH='experiments/run_smoothcylinder_transfer.sh'
CALIBRATION='docs/results/anisotropic_geometry/transfer-stage2-preparation/smoothcylinder-held-cameras.json'

if __name__=='__mp_main__':
    native.native.activate_official()


def camera_transport(audit):
    seed=Path(audit['root'])
    src=g.read(g.check(seed/'transforms_train.json',audit['files']['transforms_train.json']))
    k=np.array([[audit['focal_pixels'],0,pair.SIZE/2],[0,audit['focal_pixels'],pair.SIZE/2],[0,0,1.]])
    cameras={}
    for i,row in zip(pair.ALL,src['frames']):
        m=np.asarray(row['transform_matrix'])
        r=np.diag([1.,-1.,-1.])@m[:3,:3].T
        cameras[str(i)]=[np.column_stack((r,-r@m[:3,3]/2)).tolist(),k.tolist()]
    fitting={str(i):cameras[str(i)] for i in pair.FIT+pair.VAL}
    held={str(i):cameras[str(i)] for i in pair.HELD}
    return json.dumps(fitting,sort_keys=True,separators=(',',':')).encode(),held


def proposal():
    from hashlib import sha256
    f=g.read(ROOT/base.FREEZE)
    parent=g.read(ROOT/pilot.FREEZE)
    audit=g.read(ROOT/AUDIT)
    fit,held=camera_transport(audit)
    require(g.read(ROOT/CALIBRATION)==held,'Held camera inventory differs')
    require(audit['hypotheses']['axial']['held']['abs_median_p90_p95'][2]<.00012 and
            audit['hypotheses']['range']['held']['abs_median_p90_p95'][2]>.005,
            'Unadmitted Smoothcylinder axial depth')
    files={f'sphere/{i}.png':audit['files'][f'train/{i:04}.png'] for i in pair.FIT+pair.VAL}
    files['cameras.json']=dict(bytes=len(fit),sha256=sha256(fit).hexdigest())
    worker=set(parent['training_code'])|{ENTRY}
    code=set(f['project_files'])|worker|{LAUNCH,ENTRY,AUDIT,CALIBRATION,
         'docs/results/anisotropic_geometry/transfer-stage2-preparation/smoothcylinder-held-support.json',
         'experiments/smoothcylinder_depth_score.py',
         'experiments/audit_smoothcylinder_transfer.py', 'tests/test_smoothcylinder_transfer.py',pilot.FREEZE,base.FREEZE}
    f.pop('discovery_initializer',None)
    f.update(protocol=PROTOCOL,output=str(OUTPUT),ordered_phases=list(PHASES),acquisition_seal=g.digest(ROOT/AUDIT),
             acquisition_inputs=g.item(ROOT/AUDIT),seed=6033,assets=parent['assets'],implementation='fused',
             input_root=audit['root'],held_depth={f'depth/Image{i:04}.png':audit['files'][f'depth/Image{i:04}.png']
                                                 for i in pair.HELD},
             held_calibration=dict(path=str(ROOT/CALIBRATION),identity=g.item(ROOT/CALIBRATION)),
             arms={a:dict(files=files,rgb_root=str(OUTPUT/'rgb'),features=features)
                   for a,features in zip(ARMS,(72,144))},
             material_to_arm={'anisotropic':list(ARMS)},
             training_code={n:g.item(ROOT/n) for n in sorted(worker)},project_files={n:g.item(ROOT/n) for n in sorted(code)})
    f['scoring']=dict(cpu_threads=4,primary_ray_slots=12*len(pair.HELD)*pair.SIZE**2,
                      orientation=f['scoring']['replication'],depth_scale=7.5,endpoint=300000,
                      output_bytes=128*1024**2,normal_grazing_cosine=.2,numpy='2.2.6',open3d='0.19.0',
                      common_depth_relative_margin=.10,background_iou_harm=.005,registration_floor=.00012)
    f.pop('reference')
    f['pose_source']=dict(path=str(Path(audit['root'])/'transforms_train.json'),
                          sha256=audit['files']['transforms_train.json']['sha256'])
    return f


def authorization(f,commit,digest):
    # The inherited replication-only initializer has no role in scene transfer.
    common={k:v for k,v in f.items() if k!='material_to_arm'}
    return dict(base.authorization(common,commit,digest),ordered_phases=f['ordered_phases'],
                material_to_arm=f['material_to_arm'],
                appearance_features={a:v['features'] for a,v in f['arms'].items()},
                v2_assets=f['assets'], shared_rgb=f['arms']['N-A']['files'],held_depth=f['held_depth'])


def approval(f,args,path):
    require(not path.is_symlink() and g.digest(path)==args.authorization_sha256
            and g.read(path)==authorization(f,args.commit,args.freeze_sha256),'Exact Smoothcylinder approval required')


def context(f,args,phase):
    return dict(base_context(f,args,phase),features=f['arms'][args.arm]['features'])


def load_plan(digest):
    f=g.read(ROOT/FREEZE)
    require(g.digest(ROOT/FREEZE)==digest and f['protocol']==PROTOCOL,'Smoothcylinder freeze differs')
    worker=ROOT==Path('/worker')
    files=f['training_code' if worker else 'project_files']
    if worker:
        require({p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()}
                ==set(files)|{FREEZE,'training-worker'} and not any(p.is_symlink() for p in ROOT.rglob('*')),
                'Foreign Smoothcylinder worker files')
    for n,item in files.items():
        g.check(ROOT/n,item)
    return f


def preflight(f):
    require(f==proposal() and not OUTPUT.exists() and not OUTPUT.is_symlink()
            and disk_usage(OUTPUT.parent).free>f['resources']['batch_free_bytes'],'Smoothcylinder host preflight differs')
    official=Path(f['official_root'])
    require(check_output(['git','-C',str(official),'rev-parse','HEAD','HEAD^{tree}'],text=True).split()
            ==[g.PIN,f['upstream_tree']] and not check_output(['git','-C',str(official),'status','--porcelain']),
            'NeRO source differs')
    for root,inventory in ((official,f['official_inventory']),(Path(f['jit_cache_root']),f['jit_cache'])):
        for name,item in inventory.items():
            g.check(root/name,item)
    for name,stamp in f['jit_cache_mtime_ns'].items():
        require((Path(f['jit_cache_root'])/name).stat().st_mtime_ns==stamp,'JIT timestamp differs')
    g.check(Path(f['outside_mask_path']),f['outside_mask'])
    audit=g.read(ROOT/AUDIT)
    for name,item in audit['files'].items():
        if not name.startswith('masks_'):
            g.check(Path(audit['root'])/name,item)
    for asset in f['assets'].values():
        g.check(Path(asset['path']),{k:asset[k] for k in ('sha256','bytes')})


def stage(f):
    audit=g.read(ROOT/AUDIT)
    fit,_=camera_transport(audit)
    root=OUTPUT/'rgb'
    (root/'sphere').mkdir(parents=True)
    (root/'cameras.json').write_bytes(fit)
    for i in pair.FIT+pair.VAL:
        name=f'train/{i:04}.png'
        copyfile(g.check(Path(audit['root'])/name,audit['files'][name]),root/f'sphere/{i}.png')
    files=f['arms']['N-A']['files']
    sphere.validate(root,files,f['splits'],files['cameras.json']['sha256'])
    with patch.object(pilot,'FREEZE',FREEZE):
        from experiments.run_sphere_native_pilot import stage as pilot_stage
        pilot_stage(f,OUTPUT)


def configuration(cfg,arm,seed):
    sphere.configuration(cfg,'N-A',seed)
    cfg['name']='sphere_'+arm
    return cfg


def shader(f,arm):
    if arm=='N-A':
        return nullcontext()
    from network import field,renderer
    from experiments.sphere_native_pilot_train import assets
    from scientific_variants.sphere_native_learned_v2 import bind
    return bind(field,renderer,eta=1,assets=assets(f,pilot.NATIVE_ASSETS),implementation='fused')


def geometry_witness(trainer,report):
    state=trainer.network.state_dict()
    stable={k:v for k,v in state.items() if k.startswith(('sdf_network.','deviation_network.','outer_nerf.'))}
    require(any(k.startswith('sdf_network.') for k in stable),'Missing common geometry state')
    report['common_geometry_keys']=sorted(stable)
    report['common_geometry_initializer']=sphere.parent.state_sha(stable)


def generated_train(arm):
    from experiments.sphere_native_pilot_train import optimizer_check
    bind=sphere.parent.bind_method
    def adapt(fn,changes,**ns):
        if fn is sphere.parent.run:
            ns['configuration']=configuration
            changes=[(old,new.replace("==f['scalar_ide_features']==72","==f['arms'][f['arm']]['features']"))
                     for old,new in changes]
            witness="        geometry_witness(trainer,r)\n"
            if arm=='T-A':
                witness+="        optimizer_check(trainer,r)\n"
            changes.append(("        r0=trainer.lr_manager",witness+"        r0=trainer.lr_manager"))
            ns.update(geometry_witness=geometry_witness,optimizer_check=optimizer_check)
        return bind(fn,changes,**ns)
    with patch.object(sphere.parent,'bind_method',adapt):
        return sphere.trainer()


def train(f,args,*work):
    with shader(f,args.arm):
        generated_train(args.arm)(f,args,*work)


def extract(f,args,*work):
    with shader(f,args.arm),patch.object(sphere,'configuration',configuration),patch.object(base,'context',context):
        native.extract(f,args,*work)


def native_entry():
    with patch.object(base,'approval',approval),patch.object(base,'context',context), \
            patch.object(sphere,'trainer',lambda:train),patch.object(native,'extract',extract):
        return native.native_entry()


def finished(f,args,root):
    with patch.object(base,'context',context):
        return base.completed_training(f,args,root)


def pair_measurements(f,args,root):
    from experiments import score_sphere_nero as score
    streams=[]
    receipts=[]
    for a in ARMS:
        folder=root/a/'train'
        row=finished(f,score.arm_args(args,a),folder)
        require(row['observed_ray_batches']==300000 and row['observed_shuffles']==2,'Native ray ledger count')
        receipts.append(row)
        streams.append(score.replay_rays(folder,f['work']))
    for key in ('common_geometry_keys','common_geometry_initializer'):
        require(receipts[0][key]==receipts[1][key],'Geometry initialization differs')
    result={k:score.divergence(streams[0][:,i],streams[1][:,i]) for i,k in enumerate(('rays','cpu_rng','cuda_rng'))}
    first_reshuffle=(len(pair.FIT)*pair.SIZE**2-1)//512
    require(result['rays']['first_update'] is None or result['rays']['first_update']>first_reshuffle,
            'Ray selection differs before the native reshuffle')
    return dict(parity=result,reshuffle_after_update=first_reshuffle,
            initializer=receipts[0]['common_geometry_initializer'],
            training={a:g.item(root/a/'train/training.json') for a in ARMS})


def pair_receipt(f,args,root):
    g.write(root/'training-comparison.json',pair_measurements(f,args,root))


def verify(f,args,root):
    from experiments import score_sphere_nero as old,smoothcylinder_depth_score as depth
    for phase in PHASES[:-1]:
        require((root/(phase+'-exit-code.txt')).read_text().strip()=='0','Incomplete transfer phase')
        if '/' in phase:
            require((root/(phase+'-container-absent.txt')).read_text().strip()=='absent','Container cleanup missing')
    pair_record=g.read(root/'training-comparison.json')
    require(all(pair_record['training'][a]==g.item(root/a/'train/training.json') for a in ARMS),'Detached paired receipt')
    with patch.object(base,'ARMS',ARMS),patch.object(base,'context',context):
        depth.score(f,args,root,old.load_meshes)


def launcher():
    body=(ROOT/'experiments/run_sphere_nero_baseline.sh').read_text()
    for old,new in (('experiments/run_sphere_nero_baseline.py',ENTRY),
                    ('docs/protocols/SPHERE_SCALAR_NERO_REPLICATION_6034_V1.freeze.json',FREEZE),
                    ('experiments/run_sphere_nero_baseline.sh',LAUNCH),
                    ('SPHERE_NERO_BASELINE_AUTH','SMOOTHCYLINDER_TRANSFER_AUTH'),
                    ('launch N-I train','launch T-A train'),
                    ('for arm in N-I N-A','for arm in N-A T-A'),
                    ('--env MAX_JOBS=4','--env MAX_JOBS=4 --env TORCH_CUDA_ARCH_LIST=8.0'),
                    ('--mount "type=bind,src=$jit,dst=/inputs/jit,readonly" "$@"',
                     '--mount "type=bind,src=$jit,dst=/inputs/jit,readonly" \\\n        --mount "type=bind,src=$out/moments,dst=/inputs/moments,readonly" "$@"')):
        require(body.count(old)==(2 if old=='SPHERE_NERO_BASELINE_AUTH' else 1),'Pinned launcher substitution differs: '+old)
        body=body.replace(old,new)
    return body


def main():
    if sys.argv[1:]==['launcher']:
        print(launcher(),end='')
        return
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','stage','train','evaluate','pair','verify'))
    parser.add_argument('--arm',choices=ARMS)
    for key in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+key,required=True)
    parser.add_argument('--authorization',type=Path)
    args=parser.parse_args()
    f=load_plan(args.freeze_sha256)
    if args.phase in ('train','evaluate'):
        require(args.arm in ARMS,'Missing Smoothcylinder arm')
        # Keep patched training recipe context through the inherited extractor.
        fn=native_entry()
        fn(f,args)
        return
    base.clean(args.commit)
    approval(f,args,args.authorization or OUTPUT/'authorization.json')
    if args.phase in ('preflight','stage'):
        (preflight if args.phase=='preflight' else stage)(f)
        for value in (OUTPUT,f['image'],OUTPUT/'rgb',OUTPUT/'rgb',f['outside_mask_path'],f['jit_cache_root']):
            print(value)
    else:
        (pair_receipt if args.phase=='pair' else verify)(f,args,OUTPUT)


if __name__=='__main__':
    main()
