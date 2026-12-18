"""Data-bound preparation and exact plan for the two fresh Sphere material fits."""
import argparse
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_practical_joint_gate23 as m, sphere_pair as pair
from experiments import analyze_sphere_stage2_reference as audit
from experiments import train_sphere_stage2_transfer as train
from experiments import sphere_stage2_compatibility as compatibility
from infrastructure.signatures import require

ROOT=m.ROOT
PROTOCOL='sphere-stage2-ambient-joint-pair-v1'
FREEZE='docs/protocols/SPHERE_STAGE2_AMBIENT_JOINT_PAIR_V1.freeze.json'
OUTPUT=Path('/home/isavand/paper/evidence/sphere-stage2-ambient-joint-pair-v1-619bd5b90bdb4df89fdfebd19a0bf441')
ARMS=('N-A','T-A')
STEPS=(0,2000,4000,6000,8000,10000)
PHASES=tuple((a,p) for a in ARMS for p in ('reference','compatibility'))+tuple(
    (a,'Final-Ambient-Joint') for a in ARMS)+tuple((a,'held') for a in ARMS)
PRIOR=m.ROOT/m.FREEZE
g=audit.g


def receiver_plan(f,arm):
    r=dict(f['receivers'][arm])
    return dict(r,protocol=f['protocol'],image=f['image'],backend=f['backend'],
                reference_freeze_sha256=f['reference_freeze_sha256'],
                trainer_sha256=f['trainer_sha256'],resources=f['resources'],
                initialization=f['initialization'],ambient_initial=f['ambient_initial'],
                steps=list(STEPS),splits=dict(train=list(map(str,pair.FIT)),
                  validation=list(map(str,pair.VAL)),held_view_nvs=list(map(str,pair.HELD))),
                panel=list(pair.FIT+pair.VAL))


def stage_inputs(root,analysis):
    seal=g.read(analysis/'seal.json')
    require(seal['source']==str(root) and g.item(root/'reference-verification.json')==seal['reference_verification']
            and g.item(root/'receiving-inventory.json')==seal['receiving_inventory'],'Detached reference/receiving results')
    require(g.read(root/'reference-verification.json')['same_acquisition_RGB_admitted'],'Linear RGB admission absent')
    require(g.read(g.check(analysis/'radiometric-audit.json',seal['radiometric_audit']))['unseen_HDR_rotation_admitted'],
            'Unadmitted reserved illumination')
    inventories=g.read(root/'receiving-inventory.json')
    accepted=m.read(PRIOR)
    destination=analysis/'optimization-inputs'
    destination.mkdir()
    for arm in ARMS:
        source=root/'receivers'/arm/'worker'
        dest=destination/arm
        record=inventories[arm]
        dest.mkdir()
        for name,item in record['worker_files'].items():
            p=dest/name
            p.parent.mkdir(parents=True,exist_ok=True)
            copyfile(g.check(source/name,item),p)
            g.check(p,item)
        for name,item in accepted['data_files'].items():
            if name.startswith('initial/'):
                p=dest/name
                p.parent.mkdir(parents=True,exist_ok=True)
                copyfile(g.check(Path(accepted['roots']['data'])/name,item),p)
                g.check(p,item)
        g.write(dest/'admission.json',dict(arm=arm,mesh=record['mesh'],
            receiving_inventory=g.item(root/'receivers'/arm/'inventory.json'),
            reference_seal=g.item(analysis/'seal.json'),observations=record['observations'],
            index_sha256=record['photometric_index_sha256'],oracle_correspondence_filter=False))


def proposal(root=audit.ref.OUTPUT,analysis=audit.ANALYSIS):
    seal=g.read(analysis/'seal.json')
    require(seal['source']==str(root) and seal['receiving_inventory']==g.item(root/'receiving-inventory.json'),
            'Foreign reference seal')
    radiometric=g.read(g.check(analysis/'radiometric-audit.json',seal['radiometric_audit']))
    require(radiometric['unseen_HDR_rotation_admitted'],'Unadmitted reserved illumination')
    reference=g.read(root/'freeze.json')
    accepted=m.read(PRIOR)
    inventories=g.read(root/'receiving-inventory.json')
    receivers={}
    for arm,geometry in inventories.items():
        worker=analysis/'optimization-inputs'/arm
        data_files={p.relative_to(worker).as_posix():g.item(p) for p in sorted(worker.rglob('*')) if p.is_file()}
        require({k:v for k,v in data_files.items() if not k.startswith('initial/') and k!='admission.json'}
                ==geometry['worker_files'],'Foreign staged material input')
        for name in ('initial/ambient.json','initial/base.json'):
            require(data_files[name]==accepted['data_files'][name],'Foreign initialization anchor')
        counts={str(i):geometry['counts'][str(i)]['admitted'] for i in pair.FIT+pair.VAL}
        validation=counts[str(train.VALIDATION)]
        require(sum(counts[str(i)] for i in pair.FIT)==geometry['observations'],'Detached fitting count')
        work=dict(accepted['training_work'],shader_calls=10002+48*((validation+511)//512),
                  shadow_rays=(5120000+48+48*validation)*1536)
        limits=dict(accepted['recipe']['limits'],**work)
        compatibility_panel=dict(accepted['compatibility_panel'],camera=train.VALIDATION)
        with np.load(worker/'evaluation'/f'{train.VALIDATION}.npz',allow_pickle=False) as z:
            ids=z['pixel_indices']
            compatibility_panel['pixel_ids']=ids[np.linspace(0,len(ids)-1,24).astype(int)].tolist()
        held_count=0
        held= root/'receivers'/arm/'held'
        panel=audit.held_panel()
        for c in pair.HELD:
            name=f'evaluation/{c}.npz'
            with np.load(g.check(held/name,geometry['held_files'][name]),allow_pickle=False) as z:
                held_count+=int(np.isin(z['pixel_indices'],panel).sum())
        shadow=m.original.g15.angular_work(held_count,128,1)['shadow_directions']
        oracle_shadow=m.original.g15.angular_work(10*1024,128,1)['shadow_directions']
        hw=dict(shadow_directions=shadow,BRDF_point_directions=2*shadow,
                analytic_environment_point_directions=2*shadow,learned_environment_point_directions=shadow,
                component_point_directions=5*shadow,material_predictor_points=held_count)
        generate=arm=='N-A'
        if generate:
            hw.update(oracle_primary_rays=10*1024,oracle_independent_shadow_directions=oracle_shadow,
                      oracle_independent_BRDF_point_directions=2*oracle_shadow)
        r=dict(receiving_arm=arm,data_root=str(worker),data_files=data_files,
               geometry_admission=data_files['admission.json'],dataset_sha256=data_files['admission.json']['sha256'],
               counts=counts,fitting_observations=geometry['observations'],index_sha256=geometry['photometric_index_sha256'],
               support=dict(fitting_observations=geometry['observations'],evaluation_observations=validation,
                   training_observation_exposures=5120000,photometric_index_sha256=geometry['photometric_index_sha256'],
                   cameras=[dict(camera=int(c),common=n) for c,n in counts.items()]),
               arms={m.ARM:dict(geometry=arm)},recipe=dict(accepted['recipe'],limits=limits,work=work),
               training_work=work,compatibility_work=accepted['compatibility_work'],
               compatibility_panel=compatibility_panel,
               reference_work=dict(independent_shadow_directions=m.original.g15.angular_work(24,24,1)['shadow_directions'],
                                   independent_BRDF_point_directions=m.original.g15.angular_work(24,24,1)['shadow_directions']),
               lights={'L1':accepted['lights']['L1']},held_files=geometry['held_files'],held_root=str(held),
               held_work=hw,oracle_reference_generation=generate,held_refinement_cap=128,
               correspondence_distance=.02,oracle_identity=g.item(Path(reference['oracle_geometry']['path'])),
               oracle_path=reference['oracle_geometry']['path'],HDR_identity=g.item(analysis/'hdr.npy'),
               HDR_path=str(analysis/'hdr.npy'),
               held_calibration={str(i):[p.tolist(),k.tolist()] for i,p,k in pair.calibration() if i in pair.HELD})
        receivers[arm]=r
    files=set(accepted['sources'])|{m.FREEZE,'experiments/sphere_stage2_joint_plan.py',
        'experiments/train_sphere_stage2_transfer.py','experiments/sphere_stage2_compatibility.py',
        'experiments/sphere_stage2_held.py','experiments/run_sphere_stage2_joint.py',
        'experiments/run_sphere_stage2_joint.sh','experiments/sphere_stage2_joint_phases.sh','experiments/analyze_sphere_stage2_joint.py',
        'experiments/analyze_sphere_stage2_reference.py','experiments/sphere_stage2_material_inputs.py',
        'experiments/prepare_sphere_stage2_transfer.py','experiments/read_sphere_exr_normal.cpp','experiments/finish_sphere_stage2_reference.py',
        'tests/test_sphere_stage2_joint.py'}
    resources=dict(accepted['resources'],held_seconds=14400,held_bytes=1280*1024**2,
                   batch_bytes=24*1024**3,whole_seconds=72000)
    return dict(protocol=PROTOCOL,output=str(OUTPUT),image=accepted['image'],backend=accepted['backend'],
                reference_seal=g.item(analysis/'seal.json'),reference_root=str(root),analysis_root=str(analysis),
                reference_freeze_sha256=seal['original']['freeze_sha256'],receivers=receivers,
                initialization=accepted['initialization'],ambient_initial=accepted['ambient_initial'],
                trainer_sha256=sha256(train.boundary_test().encode()).hexdigest(),resources=resources,
                phases=[list(x) for x in PHASES],sources={name:g.item(ROOT/name) for name in sorted(files)},
                cycles_components_admitted=radiometric['component_closure_full_admitted'] and
                    radiometric['all_foreground_component_relative_L2_le_02'],
                component_reference_scope='Cycles original/rotated full scene; separate Beckmann HDR-only control')


def frozen(path,digest):
    f=g.read(path)
    require(path==ROOT/FREEZE and g.digest(path)==digest and f['protocol']==PROTOCOL,'Foreign Sphere Stage-II freeze')
    for name,item in f['sources'].items():
        g.check(ROOT/name,item)
    return f


def authorization(f,commit,digest):
    return dict(approved=True,protocol=PROTOCOL,commit=commit,freeze_sha256=digest,output=f['output'],
                phases=f['phases'],reference_seal=f['reference_seal'],image=f['image'],
                receivers={a:dict(dataset_sha256=r['dataset_sha256'],geometry_admission_sha256=r['geometry_admission']['sha256'],
                    training_work=r['training_work'],held_work=r['held_work'],
                    compatibility_work=r['compatibility_work'],reference_work=r['reference_work']) for a,r in f['receivers'].items()},
                resources=f['resources'],optimizer_updates_per_arm=10000,owned_CPU_checkpoint_roundtrips_per_arm=5,
                historical_checkpoint_reads=0,launches=1,retries=0)


def training_receipt(f,args,root,check_files=False):
    from experiments import analyze_bell_practical_joint_gate23 as parent
    from scientific_variants.geometry_tensor_ide_v1 import bind_method
    namespace=SimpleNamespace(**{**vars(m),'identity':compatibility.identity})
    check=bind_method(parent.training_receipt,[
        ("r['geometry']=='Gate22-L1'","r['geometry']==f['receiving_arm']"),
    ],m=namespace)
    r=check(f,args,root,check_files)
    from experiments.bell_joint_held_gate20 import numeric_state_hash
    name='step-10000/material-state.npz'
    state=m.numeric(m.check(root/name,r['outputs'][name]))
    require(numeric_state_hash(state)==r['endpoint_numeric_state_sha256'],'Foreign numeric endpoint')
    return r


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',action='store_true')
    args=parser.parse_args()
    if args.stage:
        stage_inputs(audit.ref.OUTPUT,audit.ANALYSIS)
    plan=proposal()
    g.write(ROOT/FREEZE,plan)
    print(g.digest(ROOT/FREEZE))
