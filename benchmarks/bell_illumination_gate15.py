"""Exact saved-data inputs and work definition for the Bell illumination comparison."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from benchmarks import bell_material_geometry_gate13_v3 as parent
from benchmarks import bell_relight_gate14_v2 as relight
from benchmarks.bell_e11 import RELIGHT

ROOT, require, read, write = parent.ROOT, parent.require, parent.read, parent.write
check, item, digest = parent.check, parent.item, parent.digest
PROTOCOL = 'bell-known-illumination-recovery-gate15-v1'
FREEZE = 'docs/protocols/BELL_ILLUMINATION_RECOVERY_GATE15_V1.freeze.json'
G13_SHA = 'e2579a78b1d823622a3051083de6bd28b46dca365aaa7366e9ebd48856dbe363'
G14_SHA = '55dab187a5f606995f0d90bf4abfd8c7df7079bbc9a7544db622004aaf9a99ca'
G13 = 'docs/results/publication_gate13/complete-v3/'
G14 = 'docs/results/publication_gate14/complete-v2/'
E11G = 'docs/evidence/BELL_MULTIVIEW_E11G_RESULTS_V1.json'
ARMS = ('L1', 'L01')
PHASES = ('references', *ARMS, 'held')
LIGHTS = dict(L0=parent.g.ENV, L1=relight.LIGHT)
HELD = relight.PANEL
STEPS = parent.STEPS
BASE, HIGH = relight.BASE, relight.HIGH
MAX_VIEW, REFINE_REFERENCE, REFINE_HELD = relight.MAX_VIEW, 1024, relight.MAX_TOTAL
PROBES = 12
SCALES = (.1, .1, .1, .05, .05, .05, .05)
HALF_STEPS = (.1, .05)
COORDINATES = ('log_mean_width', 'log_tensor_diagonal', 'log_tensor_off_diagonal',
               'linear_base_R', 'linear_base_G', 'linear_base_B', 'metallic')
SOURCES = tuple(dict.fromkeys((*relight.SOURCES, relight.FREEZE,
    'benchmarks/bell_illumination_gate15.py', 'experiments/train_bell_illumination_gate15.py',
    'experiments/bell_illumination_reference_gate15.py', 'experiments/analyze_bell_illumination_gate15.py',
    'infrastructure/bell_illumination_sensitivity_gate15.py',
    'experiments/run_bell_illumination_gate15.sh',
    'docs/protocols/BELL_ILLUMINATION_RECOVERY_GATE15_V1.md',
    'tests/scientific/test_bell_illumination_gate15.py',
    'benchmarks/bell_reference_e11.py', 'experiments/bell_quadrature_e11e.py',
    'experiments/bell_highlight_pilot_e11d.py', 'benchmarks/material_information_e14.py',
    E11G, G13+'execution.json', G13+'artifact-manifest.json',
    G14+'native-receipt.json', G14+'artifact-manifest.json', G14+'publication-manifest.json',
)))


def schedule(arm, step):
    require(arm in ARMS and 0 <= step < 10000, 'Unexpected illumination schedule request')
    return 'L1' if arm == 'L1' or step % 4 in (1, 2) else 'L0'


def paths(f, native=False):
    return dict(parent.paths(native), **{key: Path('/inputs')/key if native else Path(value)
                                        for key, value in f['additional_roots'].items()})


def probe_plan(p):
    with np.load(p/'outgoing-geometry.npz',allow_pickle=False) as saved:
        a = {key:saved[key] for key in ('camera_ids','pixel_indices','valid')}
    fitting = np.isin(a['camera_ids'], list(map(int, parent.split()['train'])))
    counts = a['valid'][fitting].sum(0)
    three = np.flatnonzero(counts==3)
    two = np.flatnonzero(counts==2)
    available = PROBES-len(three)
    require(0 <= available <= len(two), 'Too few geometry-only multiview sensitivity points')
    selected = sorted([*three, *two[np.linspace(0,len(two)-1,available).astype(int)]])
    return [dict(index=int(i), source_pixel=int(a['pixel_indices'][i]),
                 views=np.flatnonzero(fitting & a['valid'][:, i]).tolist())
            for i in selected]


def exposure_coverage(tape, count):
    indices = np.fromfile(tape,dtype='<u4')
    require(indices.size==5120000 and indices.max()<count,'Original photometric tape cardinality differs')
    paired = indices.reshape(10000,512)
    broad = np.isin(np.arange(10000)%4,(0,3))

    def summary(rows):
        visits = np.bincount(rows.ravel(),minlength=count)
        return dict(exposures=int(visits.sum()),unique_rows=int(np.count_nonzero(visits)),
                    min_exposures=int(visits.min()),max_exposures=int(visits.max()))

    return dict(single_light=summary(paired),mixed_L0=summary(paired[broad]),mixed_L1=summary(paired[~broad]))


def training_work(base, arm):
    gates = 1 if arm == 'L1' else 2
    return dict(base, shader_calls=base['shader_calls']+32*(gates-1),
                shadow_rays=base['shadow_rays']+32*24*1536*(gates-1))


def angular_work(points, cap, materials):
    rays = points*sum(x*x for x in BASE)+cap*sum(x*x for x in HIGH)
    return dict(shadow_directions=rays, environment_point_directions=rays,
                BRDF_point_directions=materials*rays)


def definition(out):
    from experiments.train_bell_illumination_gate15 import trainer_source

    original = parent.freeze(ROOT/parent.FREEZE, G13_SHA)
    unseen = relight.freeze(G14_SHA)
    oracle = Path(original['host_output'])/'K1-Oracle'
    proof = read(ROOT/(G13+'execution.json'))
    gate14 = Path(unseen['host_output'])
    # Use the accepted numeric E.11E/E.11G products, not reconstructed probe rays.
    checks = read(ROOT/E11G)
    def directory(filename, folder):
        matches = [Path(record['path']).parent for record in _inventory(checks)
                   if Path(record['path']).name == filename and Path(record['path']).parent.name == folder]
        require(matches and len(set(matches)) == 1, f'Accepted probe archive missing: {filename}')
        return matches[0]

    roots = dict(L0=oracle, relit=gate14/'analysis',
                 angles=directory('outgoing-geometry.npz', 'multiview'),
                 quadrature=directory('directions-256.npz', 'quadrature'))
    audit = read(ROOT/(G14+'artifact-manifest.json'))
    inventory = dict(L0={}, relit={}, angles={}, quadrature={})
    inventory['L0']['recovery.json'] = proof['arms']['K1-Oracle']['receipt']
    control = read(oracle/'recovery.json')
    require(control['status']=='complete' and control['optimizer_returns']==10000
            and control['freeze_sha256']==G13_SHA and control['effective_shader']==parent.SHADER
            and control['policy']==parent.POLICY and control['benchmark_sha256']==parent.GENERATION
            and control['counters']==original['arms']['K1-Oracle']['work']
            and control['initial']==proof['arms']['K1-Oracle']['initial']
            and proof['paired_initialization_and_tapes_verified'], 'Historical L0 recipe/identity differs')
    inventory['L0'].update({name:control['outputs'][name] for name in
                           ('initial.json','photometric-indices.u32le','sampling-tapes.jsonl','training.jsonl',
                            'native-reference-gate.npz')})
    selected = (('angles','outgoing-geometry.npz'), *((('quadrature', f'{kind}-{n}.npz')
                for kind in ('grid','directions') for n in BASE)))
    for key, name in selected:
        match = next(x for x in _inventory(checks) if Path(x['path']) == roots[key]/name)
        inventory[key][name] = {k:match[k] for k in ('sha256','bytes')}
    for cam in HELD:
        name = f'camera-{cam}-relighting.npz'
        inventory['relit'][name] = audit['files'][name]
    for key, files in inventory.items():
        for name, identity in files.items():
            check(roots[key]/name, identity)
    probes = probe_plan(roots['angles'])
    nviews = sum(len(p['views']) for p in probes)
    train = original['arms']['K1-Oracle']
    overlay = sha256(trainer_source().encode()).hexdigest()
    arms = {}
    for arm in ARMS:
        work = training_work(train['work'], arm)
        arms[arm] = dict(train, protocol=PROTOCOL, work=work, limits=dict(train['limits'], **work),
                         trainer_sha256=overlay)
    support = original['support']
    new = support['evaluation_observations']-unseen['common_observations']
    return dict(protocol=PROTOCOL, host_output=str(out), parent_freeze_sha256=G13_SHA,
                relighting_freeze_sha256=G14_SHA, additional_roots={k:str(v) for k,v in roots.items()},
                additional_inputs=inventory, support=support, image=original['image'], backend=original['backend'],
                steps=STEPS, splits=original['splits'], policy=original['policy'], shader=original['shader'],
                reference_freeze_sha256=original['reference_freeze_sha256'], base_initial=original['base_initial'],
                O1_handoff=original['O1_handoff'], arms=arms, phases=list(PHASES),
                lighting=LIGHTS, reserved_unseen_illumination=RELIGHT, exposure=1, indirect='zero',
                training_schedule={'L1':['L1'], 'L01':['L0','L1','L1','L0']},
                training_exposures={'L0':[5120000,0], 'L1':[0,5120000], 'L01':[2560000,2560000]},
                exposure_replay=exposure_coverage(oracle/'photometric-indices.u32le',support['fitting_observations']),
                convergence=unseen['convergence'], base_grids=list(BASE), refinement_grids=list(HIGH),
                max_refinement_per_camera=MAX_VIEW, max_reference_refinement=REFINE_REFERENCE,
                max_held_refinement=REFINE_HELD, reference_observations_to_generate=new,
                reference_work=angular_work(new,REFINE_REFERENCE,1),
                held_work=angular_work(unseen['common_observations'],REFINE_HELD,2),
                sensitivity=dict(probes=probes, coordinates=list(COORDINATES), scales=list(SCALES),
                                 half_steps=list(HALF_STEPS), fitting_view_pairs=nviews,
                                 BRDF_point_directions=nviews*(1+4*len(SCALES))*sum(n*n for n in BASE),
                                 light_weighted_directions=2*nviews*(1+4*len(SCALES))*sum(n*n for n in BASE),
                                 environment_point_directions=2*PROBES*sum(n*n for n in BASE)),
                resources=dict(original['resources'], reference_seconds=21600, reference_inner_seconds=21540,
                               held_seconds=3600, held_inner_seconds=3540, verifier_seconds=600,
                               analysis_seconds=1800, whole_seconds=47640,
                               reference_output_bytes=2*1024**3, held_output_bytes=512*1024**2,
                               batch_output_bytes=19*1024**3),
                sources={name:digest(ROOT/name) for name in SOURCES})


def _inventory(tree):
    if isinstance(tree, dict):
        if {'path','bytes','sha256'} <= tree.keys():
            yield tree
        else:
            for x in tree.values():
                yield from _inventory(x)
    elif isinstance(tree, list):
        for x in tree:
            yield from _inventory(x)


def freeze(sha, *, verify_archives=False):
    path = ROOT/FREEZE
    require(digest(path) == sha, 'Gate 15 freeze digest differs')
    f = read(path)
    out = Path(f['host_output'])
    require(out == out.resolve() and out.parent == Path('/home/isavand/paper/evidence')
            and out.name.startswith('bell-illumination-gate15-') and f['protocol']==PROTOCOL
            and set(f['sources']) == set(SOURCES)
            and all(digest(ROOT/name)==identity for name,identity in f['sources'].items()),
            'Gate 15 source/freeze identity differs')
    # Host checks can reconstruct the definition, including immutable roots inaccessible in the container.
    if verify_archives:
        require(f == definition(out), 'Gate 15 definition differs')
    return f


def authorization(f, commit, sha):
    return dict(approved=True, protocol=PROTOCOL, commit=commit, freeze_sha256=sha,
                host_output=f['host_output'], image=f['image'], backend=f['backend'], phases=f['phases'],
                researcher_admitted_dataset=True, benchmark_generation_sha256=parent.GENERATION,
                O1_handoff_sha256=f['O1_handoff']['sha256'], resources=f['resources'],
                reference_work=f['reference_work'], held_work=f['held_work'], sensitivity=f['sensitivity'],
                training_exposures=f['training_exposures'], maximum_execution_launches=1,
                CPU_pickle='Only 10 owned roundtrips at 2k/4k/6k/8k/10k across L1 and L01',
                historical_checkpoint_loading=False, third_light_rendering=False, retries=False)


def verify_input_files(f, p):
    for key, files in f['additional_inputs'].items():
        for name, identity in files.items():
            check(p[key]/name, identity)


def verified_control(f, p):
    verify_input_files(f, p)
    return read(p['L0']/'recovery.json')
