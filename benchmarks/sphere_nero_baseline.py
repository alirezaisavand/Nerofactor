"""Freeze and approval binding for the sealed Sphere NeRO comparison."""
from pathlib import Path
from shutil import disk_usage
from subprocess import check_output
import os

from benchmarks import bell_nero_gate29 as gate
from benchmarks import sphere_pair as pair
from infrastructure.signatures import require

ROOT = gate.ROOT
PROTOCOL = 'sphere-scalar-nero-replication-6034-v1'
FREEZE = 'docs/protocols/SPHERE_SCALAR_NERO_REPLICATION_6034_V1.freeze.json'
ACQUISITION = Path('/home/isavand/paper/evidence/sphere-matched-v1-63d57532cf944179ba3cdf2f92575614')
INPUTS = 'docs/results/anisotropic_geometry/acquisition-v1/baseline-inputs.json'
SEAL = 'ac8134e0a3fa881f6801facbb47f0db388b8f253fd5882426d07525f360d78d2'
OUTPUT = '/home/isavand/paper/evidence/sphere-scalar-nero-replication-6034-v1-c7cc2fd5c21a4b349dfdb9cf1659feb1'
ARMS = ('N-I', 'N-A')
STEPS = (50000, 150000, 300000)
PHASES = ('N-I/train', 'N-A/train', 'pair', 'N-I/evaluate', 'N-A/evaluate', 'verify')


def proposal():
    from experiments import sphere_nero as adapter
    parent = gate.read(ROOT/gate.FREEZE)
    inputs = gate.read(ROOT/INPUTS)
    data = gate.read(ACQUISITION/'seal.json')
    require(gate.digest(ACQUISITION/'seal.json') == inputs['acquisition_seal_sha256'] == SEAL
            and data['contrast_screen'] and inputs['protocol']=='sphere-matched-acquisition-v1',
            'Unadmitted Sphere acquisition')
    for arm, values in inputs['arms'].items():
        prefix = f'training/{arm[-1]}/'
        require(values['files']=={k[len(prefix):]:v for k,v in data['files'].items() if k.startswith(prefix)},
                'Detached Sphere training files')
    # Authenticate the historical transport by raw pixel roles before deriving
    # correctly named new arms. The original files stay byte-for-byte intact.
    role_file = 'docs/results/anisotropic_geometry/baseline-v2-scoring-recovery/material-correspondence.json'
    roles = gate.read(ROOT/role_file)
    require(roles['acquisition_seal']==SEAL and roles['material_to_arm']=={'isotropic':'N-A','anisotropic':'N-I'},
            'Detached Sphere material correspondence')
    arms = {label:inputs['arms'][roles['material_to_arm'][material]]
            for label,material in (('N-I','isotropic'),('N-A','anisotropic'))}
    f = {k: parent[k] for k in ('upstream_commit','upstream_tree','official_root','mounted_official',
          'official_inventory','jit_cache_root','jit_cache','jit_cache_mtime_ns','image',
          'upstream_trace_binary','outside_mask_path','outside_mask','domain','seed')}
    worker = set(parent['training_code']) | {'benchmarks/sphere_pair.py','benchmarks/sphere_nero_baseline.py',
                                            'experiments/sphere_nero.py','experiments/sphere_nero_observation.py','experiments/run_sphere_nero_baseline.py'}
    files = worker | {INPUTS, 'experiments/run_sphere_nero_baseline.sh',
        'experiments/score_sphere_nero.py','tests/test_sphere_nero_baseline.py','tests/test_sphere_nero_staging.py',
        'docs/results/anisotropic_geometry/phase1/scene.json',
        'experiments/bell_nero_gate29_evaluate.py','experiments/bell_geometry_gate11_evaluate.py',
        'experiments/evaluate_bell_geometry_gate25.py','experiments/verify_bell_nero_gate29.py',
        'benchmarks/bear_gate31.py','benchmarks/bell_geometry_gate102.py',
        role_file,'benchmarks/sphere_material_roles.py',
        'experiments/sphere_replication_metrics.py','tests/test_sphere_replication.py',
        'infrastructure/verified_ray_backend.py','docs/evidence/RAY_BACKEND_E11C_ACCEPTANCE_V2.json'}
    resources = dict(parent['resources'], evaluate_inner_seconds=10740, evaluate_watchdog_seconds=10800,
                     verify_watchdog_seconds=14400, pair_watchdog_seconds=3600, batch_watchdog_seconds=300600,
                     batch_free_bytes=96*1024**3)
    w = dict(updates=300000, validation_calls=60, periodic_saves=300, best_saves=60,
             train_rays=300000*512, validation_rays=60*adapter.VAL_RAYS, field_tiles=3*512,
             field_points=3*512**3, official_extractions=3, shared_extractions=3,
             owned_cpu_loads=4, shuffle_permutations=2)
    for role in ('train','validation'):
        w[role+'_sample_slots'] = 160*w[role+'_rays']
    reference = gate.read(ROOT/'docs/results/anisotropic_geometry/phase1/scene.json')['external_mesh']
    camera = dict(parent['camera_witness'], fitting_pose_rows=len(pair.FIT),
                  constructed_ray_rows=len(pair.FIT)*pair.SIZE**2, pixels=adapter.PIXELS,
                  single_pose_calls=len(pair.FIT), prefix_ray_rows=2*len(pair.FIT)*len(adapter.PIXELS))
    f.update(protocol=PROTOCOL, output=OUTPUT, acquisition_seal=SEAL, acquisition_inputs=gate.item(ROOT/INPUTS),
             arms=arms, seed=6034, scalar_ide_features=72, material_to_arm={'isotropic':'N-I','anisotropic':'N-A'},
             discovery_initializer='af1c312690f4ea5fdf59eb56c833ad6e3030ef5a8539e91fe9aa021645910921',
             splits=adapter.SPLIT, camera_witness=camera, work=w, resources=resources,
             reference=dict(path=reference['path'], identity=gate.item(Path(reference['path']))),
             pose_source=dict(path=str(pair.SOURCE), sha256=pair.POSE_HASH),
             scoring=dict(reference_sha256=reference['sha256'], surface_samples=262144,
                 sampling_seeds=[6033, 6034], replication=dict(
                     dent_threshold=.01, area_margin=.005, global_family_alpha=.005, local_family_alpha=.005,
                     distance_tolerance=2e-6, distance_probe_count=16, max_brute_triangle_tests=256000000,
                     scipy='1.15.3', trimesh='4.6.10', orientation_offset=.004, orientation_sdf_deadband=1e-6, min_orientation_area_fraction=.9),
                 fscore_diagonal_fractions=[.005,.01,.02],
                 repeat_difference_multiplier=1., sampling_family_alpha=.01, output_bytes=2*1024**3,
                 relative_penalty=.20, uncertainty_multiplier=3, cpu_threads=4,
                 primary_ray_slots=13*100*pair.SIZE**2,
                 distance_query_slots=2*262144*25, numpy='2.2.6', open3d='0.19.0',
                 interpreter='/home/isavand/farima/bin/python3',
                 interpreter_sha256=gate.digest(Path('/home/isavand/farima/bin/python3'))),
             training_code={n:gate.item(ROOT/n) for n in sorted(worker)},
             project_files={n:gate.item(ROOT/n) for n in sorted(files)})
    require(f['reference']['identity']['sha256']==reference['sha256'],'Detached reference mesh')
    return f


def plan(expected):
    require(gate.digest(ROOT/FREEZE)==expected,'Sphere baseline freeze digest differs')
    f = gate.read(ROOT/FREEZE)
    require(f['protocol']==PROTOCOL and f['upstream_commit']==gate.PIN,'Unexpected Sphere protocol')
    files = f['training_code'] if ROOT==Path('/worker') else f['project_files']
    for name, identity in files.items():
        gate.check(ROOT/name, identity)
    if ROOT==Path('/worker'):
        require({p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()}
                ==set(files)|{FREEZE,'training-worker'} and not any(p.is_symlink() for p in ROOT.rglob('*')),
                'Foreign fitting worker file')
    return f


def authorization(f,commit,freeze):
    return dict(approved=True,protocol=f['protocol'],commit=commit,freeze_sha256=freeze,
        output=f['output'], image=f['image'],upstream_commit=f['upstream_commit'],
        upstream_tree=f['upstream_tree'], acquisition_seal=f['acquisition_seal'], seed=f['seed'],
        launches=1,retries=0,ordered_phases=list(PHASES),work_per_arm=f['work'], resources=f['resources'],
        scoring=f['scoring'], camera_witness=f['camera_witness'], material_updates=0, historical_loads=0,
                **({k:f[k] for k in ('material_to_arm','scalar_ide_features','discovery_initializer')} if 'material_to_arm' in f else {}),
        owned_cpu_checkpoint_steps_per_arm=[1000,*STEPS])


def approval(f,args,path):
    require(not path.is_symlink() and gate.digest(path)==args.authorization_sha256 and
            gate.read(path)==authorization(f,args.commit,args.freeze_sha256),'Exact Sphere approval required')


def clean(commit):
    require(check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==commit
            and not check_output(['git','status','--porcelain','--untracked-files=all'],cwd=ROOT),
            'Expected clean authorized source commit')


def preflight(f):
    from experiments.sphere_nero import validate
    from benchmarks.sphere_material_roles import audit_roles
    require(f==proposal(),'Current Sphere sources or admitted assets differ')
    roles=audit_roles(ACQUISITION, f)
    require(roles['material_to_arm']=={'isotropic':'N-I','anisotropic':'N-A'},
            'The Sphere fitting roots do not match their declared material roles')
    output=Path(f['output'])
    require(not os.path.lexists(output) and disk_usage(output.parent).free>f['resources']['batch_free_bytes'],
            'Output already used or insufficient space')
    official=Path(f['official_root'])
    require(check_output(['git','-C',str(official),'rev-parse','HEAD','HEAD^{tree}'],text=True).split()
            ==[gate.PIN,f['upstream_tree']] and not check_output(['git','-C',str(official),'status','--porcelain']),
            'Official source identity differs')
    for root, inventory in ((official,f['official_inventory']), (Path(f['jit_cache_root']),f['jit_cache'])):
        for name, identity in inventory.items():
            gate.check(root/name,identity)
    for name, stamp in f['jit_cache_mtime_ns'].items():
        require((Path(f['jit_cache_root'])/name).stat().st_mtime_ns==stamp,'JIT time differs')
    gate.check(Path(f['outside_mask_path']),f['outside_mask'])
    for arm in ARMS:
        item=f['arms'][arm]
        validate(Path(item['rgb_root']),item['files'],f['splits'],item['files']['cameras.json']['sha256'])


def context(f,args,phase):
    return dict(gate.context(f,args,phase),protocol=f['protocol'],arm=args.arm,
                acquisition_seal=f['acquisition_seal'])


def completed_training(f,args,root):
    from experiments.sphere_nero import ACCESS, RETAIN, parent
    from scientific_variants.geometry_tensor_ide_v1 import bind_method
    check=bind_method(gate.completed_training, [
        ("a['last_validation']['camera']=='58'", "a['last_validation']['camera']=='5'"),
        ('workspace/data/model/bell_shape/model.pth', 'workspace/data/model/sphere_'+args.arm+'/model.pth'),
        ("a['data_access']=={role:{key:n for key in ('rgb','K','pose')}\n"
         "                                   for role,n in (('train',122),('validation',1))}", "a['data_access']==ACCESS")
    ], context=context, ACCESS=ACCESS, KEEP=RETAIN)
    return check(f,args,root)
