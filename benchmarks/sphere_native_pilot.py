"""Frozen conditional Stage-I Sphere pilot with a shared anisotropic acquisition."""
from pathlib import Path
from shutil import disk_usage
from subprocess import check_output

from benchmarks import sphere_nero_baseline as baseline
from benchmarks.sphere_nero_baseline import gate
from infrastructure.signatures import require

ROOT = gate.ROOT
FREEZE = 'docs/protocols/SPHERE_V2_NATIVE_PILOT_V2.freeze.json'
PROTOCOL = 'sphere-v2-native-pilot-v2'
OUTPUT = '/home/isavand/paper/evidence/sphere-v2-native-pilot-v2-87dd6ddd9a874593896c056601e0cee'
ARMS = ('I-A', 'T-A')
ENDPOINT = 50000
PHASES = ('probe/native', 'admission', 'I-A/train', 'T-A/train', 'pair',
          'I-A/evaluate', 'T-A/evaluate', 'verify')
NATIVE_ASSETS = Path('/inputs/moments')
PREPARATION = 'docs/results/anisotropic_geometry/native-pilot-preparation'
DEVELOPMENT = 'docs/results/anisotropic_geometry/native-pilot-development-v1/metrics.json'
REFERENCE = Path('/home/isavand/paper/evidence/sphere-v2-native-pilot-reference-v1-e573acc53305496682fd868cc98cfd09')
EXTRA_WORKER = (
    'benchmarks/sphere_native_pilot.py', 'experiments/run_sphere_native_pilot.py',
    'experiments/sphere_native_pilot_train.py', 'scientific_variants/sphere_native_learned_v2.py',
    'scientific_variants/sphere_v2_real.py', 'scientific_variants/sphere_anchored_moments.py',
    'scientific_variants/sphere_v2_fast.py', 'scientific_variants/sphere_v2_fast_kernels.cu',
    'scientific_variants/sphere_moments.py', 'scientific_variants/geometry_spd_appearance_gate28.py',
    'scientific_variants/geometry_tensor_ide_v1.py', 'scientific_variants/donut_tensor_d8.py',
    'scientific_variants/geometry_appearance_gate27.py', 'benchmarks/beckmann_reflectance_v2.py',
)


def proposal():
    parent = gate.read(ROOT/baseline.FREEZE)
    parent.pop('scalar_ide_features')
    parent.pop('discovery_initializer')
    prep = gate.read(ROOT/'docs/results/anisotropic_geometry/learned-transfer-v1/native-preparation.json')
    ref = gate.read(ROOT/PREPARATION/'reference.json')
    worker = set(parent['training_code']) | set(EXTRA_WORKER)
    files = worker | set(parent['project_files']) | {
        baseline.FREEZE, 'experiments/run_sphere_native_pilot.sh', 'experiments/sphere_native_pilot_probe.py',
        'experiments/sphere_native_pilot_reference.py', 'experiments/sphere_native_pilot_score.py',
        'scientific_sources/geometry_g/network/field.py', 'tests/test_sphere_native_pilot.py',
        PREPARATION+'/reference.json', DEVELOPMENT,
    }
    work = dict(parent['work'], updates=ENDPOINT, validation_calls=10, periodic_saves=50, best_saves=10,
                train_rays=ENDPOINT*512, validation_rays=10*72900, field_tiles=512, field_points=512**3,
                official_extractions=1, shared_extractions=1, owned_cpu_loads=2, shuffle_permutations=1)
    for role in ('train', 'validation'):
        work[role+'_sample_slots'] = 160*work[role+'_rays']
    return dict(parent, protocol=PROTOCOL, output=OUTPUT, endpoint=ENDPOINT, scheduler_horizon=300000,
                seed=6033, appearance_features=144, material_to_arm={'anisotropic': list(ARMS)},
                arms={name: dict(parent['arms']['N-A'], eta=eta) for eta, name in enumerate(ARMS)},
                work=work, assets={k:dict(v, bytes=Path(v['path']).stat().st_size) for k,v in prep['assets'].items()},
                probe_reference=ref,implementation='fused',
                development_evidence=gate.item(ROOT/DEVELOPMENT),
                probe=dict(native_slots=160, benchmark_rays=512, benchmark_warmup=5, benchmark_steps=12,
                           benchmark_step=15001, benchmark_ratio=1.30, replay_atol=2e-6,
                           numeric_cases_per_device=6, numeric_value_atol=2e-5, numeric_gradient_atol=2e-4,
                           numeric_rtol=2e-3,
                           fp32_gradient_atol=2e-3, objective_probe_step=1000, geometry_axes=3,
                           reference_distance=.006, depth_coordinate_scale=.1, required_improvement_pp=5., maximum_rgb_ratio=1.05,
                           minimum_resolved=6, minimum_profile_groups=4, gradient_floor=2e-5,
                           witness_tf32=False,native_calls=165,native_sample_slots=5907840),
                screen=dict(relative_error=.10, dent_area=.005, silhouette_floor=.005,
                            distance_floor=2e-6, primary='shared policy at fixed 50k'),
                resources=dict(parent['resources'], native_inner_seconds=3540, native_watchdog_seconds=3600,
                    train_inner_seconds=43140, train_watchdog_seconds=43200, evaluate_inner_seconds=3540,
                    evaluate_watchdog_seconds=3600, verify_watchdog_seconds=14400,
                    admission_watchdog_seconds=300, pair_watchdog_seconds=3600, batch_watchdog_seconds=117000,
                    batch_free_bytes=64*1024**3),
                scoring=dict(parent['scoring'], primary_ray_slots=5*100*1080**2,
                             distance_query_slots=2*262144*9),
                project_files={s:gate.item(ROOT/s) for s in sorted(files)},
                training_code={s:gate.item(ROOT/s) for s in sorted(worker)})


def plan(expected):
    f = gate.read(ROOT/FREEZE)
    require(gate.digest(ROOT/FREEZE)==expected and f['protocol']==PROTOCOL
            and f['upstream_commit']==gate.PIN and f['endpoint']==ENDPOINT,
            'Native pilot freeze differs')
    files = f['training_code'] if ROOT==Path('/worker') else f['project_files']
    if ROOT==Path('/worker'):
        require({p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()}==
                set(files)|{FREEZE,'training-worker'} and not any(p.is_symlink() for p in ROOT.rglob('*')),
                'Unexpected fitting worker code')
    for name, identity in files.items():
        gate.check(ROOT/name, identity)
    return f


def authorization(f, commit, digest):
    return dict(approved=True, launches=1, retries=0, protocol=PROTOCOL, commit=commit,
                freeze_sha256=digest, output=f['output'], ordered_phases=list(PHASES),
                owned_checkpoint_steps_per_arm=[1000,ENDPOINT], historical_checkpoint_reads=0,
                continuation_updates=0, fresh_reference_directions=0, moment_network_updates=0,
                **{k:f[k] for k in ('upstream_commit','upstream_tree','image','seed','acquisition_seal',
                    'appearance_features','arms','material_to_arm','scheduler_horizon','endpoint','work','camera_witness',
                    'resources','assets','probe_reference','probe','screen','scoring','implementation','development_evidence')})


def approval(f, args, path):
    require(not path.is_symlink() and gate.digest(path)==args.authorization_sha256
            and gate.read(path)==authorization(f,args.commit,args.freeze_sha256), 'Exact native pilot approval required')


def context(f, args, phase):
    return dict(baseline.context(f,args,phase), appearance_features=f['appearance_features'])


def preflight(f):
    from benchmarks.sphere_material_roles import audit_roles
    from experiments.sphere_nero import validate

    output = Path(f['output'])
    require(f==proposal() and not output.exists() and not output.is_symlink() and
            disk_usage(output.parent).free>f['resources']['batch_free_bytes'], 'Pilot inputs or output preflight differs')
    evidence=gate.read(gate.check(ROOT/DEVELOPMENT,f['development_evidence']))
    require(evidence['admitted'] and evidence['geometry_updates']==0,'Missing development admission')
    inherited = gate.read(ROOT/baseline.FREEZE)
    roles = audit_roles(baseline.ACQUISITION,inherited)
    require(roles['material_to_arm']=={'isotropic':'N-I','anisotropic':'N-A'}
            and all(f['arms'][name]['rgb_root']==inherited['arms']['N-A']['rgb_root'] for name in ARMS),
            'Pilot material roles differ')
    official = Path(f['official_root'])
    require(check_output(['git','-C',str(official),'rev-parse','HEAD','HEAD^{tree}'], text=True).split()
            ==[gate.PIN,f['upstream_tree']] and not
            check_output(['git','-C',str(official),'status','--porcelain']), 'Official source differs')
    for root, inventory in ((official,f['official_inventory']),(Path(f['jit_cache_root']),f['jit_cache'])):
        for name, identity in inventory.items():
            gate.check(root/name,identity)
    for name, stamp in f['jit_cache_mtime_ns'].items():
        require((Path(f['jit_cache_root'])/name).stat().st_mtime_ns==stamp,'JIT timestamp differs')
    gate.check(Path(f['outside_mask_path']),f['outside_mask'])
    gate.check(Path(f['reference']['path']),f['reference']['identity'])
    for value in f['assets'].values():
        gate.check(Path(value['path']),{k:value[k] for k in ('sha256','bytes')})
    for key, value in f['probe_reference']['files'].items():
        gate.check(Path(f['probe_reference']['output'])/key,value)
    arm=f['arms']['I-A']
    validate(Path(arm['rgb_root']),arm['files'],f['splits'],arm['files']['cameras.json']['sha256'])
