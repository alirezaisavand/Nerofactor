"""Frozen known-versus-learned illumination on the Gate 16 Bell acquisition."""
from hashlib import sha256
from pathlib import Path

from benchmarks import bell_geometry_tensor_gate19 as gate19

ROOT, read, write, check, item, digest, require, numeric = (
    gate19.ROOT, gate19.read, gate19.write, gate19.check, gate19.item,
    gate19.digest, gate19.require, gate19.numeric)
g16, g15, g13 = gate19.g16, gate19.g15, gate19.g13
PROTOCOL = 'bell-joint-material-illumination-gate20-v1'
FREEZE = 'docs/protocols/BELL_JOINT_MATERIAL_ILLUMINATION_GATE20_V1.freeze.json'
KNOWN, AMBIENT, D2 = 'Final-Ambient', 'Final-Ambient-Joint', 'D2-Joint'
ARMS = (AMBIENT, D2)
PHASES = (*ARMS, 'held')
STEPS, HELD = gate19.STEPS, gate19.HELD
LIGHTS = ('estimated', 'L1', 'third')
ROLES = tuple(f'{arm}/{light}' for arm in ARMS for light in LIGHTS)
D2_PROOF = 'docs/results/publication_gate13/complete-v3/execution.json'
G16_NUMERIC = 'docs/results/publication_gate16/complete-v2/artifact-manifest.json'
G19_PROOF = 'docs/results/publication_gate19/complete-v1/publication-manifest.json'
LEARNED = dict(architecture='original A direction IDE(5) + weight-normalized 72/256/256/256/3 MLP',
               active_parameters=151814, exp_logit_cap=20, output='exp(clamp(logit,max=20))',
               initialization='original fresh D2 module, terminal bias log(.5)',
               indirect='exactly zero', fitting_target='original Gate 15 L1 RGB only',
               known_gate='fixed true material and analytic L1 only in no-grad admission',
               learned_render_precision='exact original MLP in FP32 at FP32-rounded world directions; FP64 integration',
               gain_alignment='one nonnegative scalar across RGB, evaluation metrics only',
               light_map_max_abs=2e-5, light_map_relative_L2=2e-6)
SOURCES = (*g16.SOURCES, gate19.G16_RESULTS, G16_NUMERIC, gate19.PREPARATION, G19_PROOF, D2_PROOF,
           'benchmarks/bell_geometry_tensor_gate19.py', 'experiments/bell_geometry_tensor_gate19.py',
           'experiments/analyze_bell_geometry_tensor_gate19.py', 'experiments/cat_confirmation_gate18_v5.py',
           'experiments/cat_diffuse_compatibility_gate18.py', 'scientific_sources/material_a/network/field.py',
           'scientific_sources/material_a/utils/ref_utils.py', 'experiments/donut_relighting_gate6_v1.py',
           'benchmarks/bell_joint_gate20.py', 'experiments/bell_joint_gate20.py',
           'experiments/bell_joint_held_gate20.py', 'experiments/analyze_bell_joint_gate20.py',
           'experiments/run_bell_joint_gate20.sh', 'tests/scientific/test_bell_joint_gate20.py',
           'docs/protocols/BELL_JOINT_MATERIAL_ILLUMINATION_GATE20_V1.md')


def paths(f, native=False):
    p = g16.paths(gate19.original(), native)
    p['completed_g16'] = Path('/inputs/completed_g16' if native else f['gate16_path'])
    return p


def archives(f, p):
    refs, _, _ = gate19.archives(f, p)
    native, held = gate19.archive_receipts(p)
    d2 = read(check(p['L0']/'recovery.json', f['anchors'][D2]))
    require(native[KNOWN]['initial']==read(p[KNOWN]) and d2['outputs']['initial.json']==f['base_initial_file']
            and d2['initial']['anchor_projection_sha256']==read(p['initial'])['state_sha256'],
            'Gate 20 immutable material initialization anchors differ')
    return refs, {AMBIENT:native[KNOWN], D2:d2}, held


def work(points, refinements):
    base = g15.angular_work(points, refinements, len(ARMS))
    rays = base['shadow_directions']
    return dict(base, environment_point_directions=2*rays, learned_environment_point_directions=2*rays,
                component_point_directions=len(ROLES)*rays)


def definition(out):
    from experiments import bell_joint_gate20 as trainer
    old = gate19.original()
    anchor = g16.prior()
    learned_arms = {AMBIENT:old['arms'][KNOWN], D2:anchor['arms']['L01']}
    arms = {}
    for arm, recipe in learned_arms.items():
        counts = dict(recipe['work'])
        if arm==D2:  # Only one isolated 32-draw admission, under L1.
            counts['shader_calls'] -= 32
            counts['shadow_rays'] -= 32*24*1536
        arms[arm] = dict(recipe,protocol=PROTOCOL,illumination='learned_directional_v1',
                         trainer_sha256=sha256(trainer.trainer_source(arm).encode()).hexdigest(),
                         work=counts,limits=dict(recipe['limits'],**counts))
    geometry = read(ROOT/G19_PROOF)
    require(geometry['status']=='verified_complete' and geometry['primary_step']==10000,
            'Gate 19 geometry factor evidence is incomplete')
    gate16 = read(ROOT/gate19.G16_RESULTS)
    base = read(ROOT/D2_PROOF)
    compatibility = read(ROOT/gate19.PREPARATION)['compatibility_pixels']
    from experiments.cat_diffuse_compatibility_gate18 import AZIMUTH_SEED, SPEC_SEED, DIFFUSE
    resources = dict(old['resources'],whole_seconds=34200,held_seconds=10800,held_inner_seconds=10740,
                     analysis_seconds=2400)
    require(all(a['geometry']=='oracle' for a in arms.values()) and len(compatibility)==24
            and gate16['status']=='verified_complete' and gate16['freeze_sha256']==gate19.G16_SHA,
            'Gate 20 common support, geometry or known history differs')
    return dict(old,protocol=PROTOCOL,host_output=str(out),gate16_path=gate16['evidence_output'],
                directional_support_sha256=read(ROOT/gate19.PREPARATION)['directional_support_sha256'],
                anchors={AMBIENT:read(check(ROOT/G16_NUMERIC,gate16['files']['artifact-manifest.json']))['native'][KNOWN],
                         D2:base['arms']['K1-Oracle']['receipt']},
                base_initial_file=anchor['additional_inputs']['L0']['initial.json'],
                resources=resources,phases=list(PHASES),arms=arms,learned_light=LEARNED,
                training_schedule={arm:['learned-directional'] for arm in ARMS},
                training_exposures={arm:5120000 for arm in ARMS},
                held_roles=list(ROLES),held_work=work(19516,g15.REFINE_HELD),
                light_reload_map_directions=2*32768,geometry_evidence=item(ROOT/G19_PROOF),
                compatibility_diffuse=dict(policy='rotated_azimuth_v1',camera=58,pixels=compatibility,
                    seed_diffuse=list(range(AZIMUTH_SEED,AZIMUTH_SEED+32)),seed_specular=list(range(SPEC_SEED,SPEC_SEED+32)),
                    diffuse_samples=DIFFUSE,radial_strata_randomized=False),
                sources={name:digest(ROOT/name) for name in dict.fromkeys((*SOURCES,g16.FREEZE))})


def freeze(path, sha):
    require(path==ROOT/FREEZE and digest(path)==sha,'Foreign Gate 20 freeze path or digest')
    f=read(path)
    out=Path(f['host_output'])
    require(out.resolve()==out and out.parent==Path('/home/isavand/paper/evidence')
            and out.name.startswith('bell-joint-gate20-v1-') and f==definition(out),
            'Gate 20 definition differs')
    return f


def authorization(f, commit, sha):
    return dict(approved=True,protocol=PROTOCOL,commit=commit,freeze_sha256=sha,host_output=f['host_output'],
                image=f['image'],backend=f['backend'],phases=f['phases'],resources=f['resources'],
                researcher_admitted_dataset=True,benchmark_generation_sha256=g13.GENERATION,
                O1_handoff_sha256=f['O1_handoff']['sha256'],offline_l1_admission=f['offline_admission'],
                learned_light=f['learned_light'],directional_support_sha256=f['directional_support_sha256'],
                anchors=f['anchors'],held_roles=f['held_roles'],held_work=f['held_work'],
                training_work={arm:f['arms'][arm]['work'] for arm in ARMS},
                training_exposures=f['training_exposures'],compatibility_diffuse=f['compatibility_diffuse'],
                light_reload_map_directions=f['light_reload_map_directions'],primary_rays=0,
                optimizer_updates=20000,new_reference_integrations=0,illumination_search=False,
                CPU_pickle='Only the ten newly emitted checkpoints at the frozen 2k boundaries, five per arm',
                maximum_execution_launches=1,historical_checkpoint_loading=False,retries=False)
