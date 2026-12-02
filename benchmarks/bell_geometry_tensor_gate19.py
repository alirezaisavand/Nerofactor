"""Frozen geometry × representation comparison using admitted Bell evidence."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from benchmarks import bell_tensor_gate16_v2 as g16
from benchmarks.donut_recovery_v1 import numeric

ROOT, read, write, check, item, digest, require = g16.ROOT, g16.read, g16.write, g16.check, g16.item, g16.digest, g16.require
g15 = g16.g15
g13 = g15.parent
SHADER, ACTIVE_SHADER, pair = g16.SHADER, g16.ACTIVE_SHADER, g16.pair
PROTOCOL = 'bell-geometry-tensor-gate19-v1'
FREEZE = 'docs/protocols/BELL_GEOMETRY_TENSOR_GATE19_V1.freeze.json'
G16_SHA = 'ac9e9eac8dc9224e72bdbed5257241c5d9445a1bcf960faf88d0a1643277cb3f'
G16_RESULTS = 'docs/results/publication_gate16/complete-v2/publication-manifest.json'
G14_RESULTS = 'docs/results/publication_gate14/complete-v2/artifact-manifest.json'
CAT = 'docs/results/publication_gate18/complete-v6/publication-manifest.json'
PREPARATION = 'docs/results/publication_gate19/preparation-v1/inventory.json'
CONTROLS = dict(zip(('Final-Chart-O1', 'Final-Ambient-O1'), g16.ARMS))
ARMS = tuple(CONTROLS)
PHASES = ('reference', *ARMS, 'held')
STEPS, HELD, CAMERA = g16.STEPS, g16.HELD, 58
ROLES = dict(L1=ARMS, third=('true-O1', *ARMS))
SOURCES = (g16.FREEZE, G16_RESULTS, G14_RESULTS, CAT, PREPARATION,
           'benchmarks/bell_geometry_tensor_gate19.py', 'experiments/bell_geometry_tensor_gate19.py',
           'experiments/analyze_bell_geometry_tensor_gate19.py', 'experiments/run_bell_geometry_tensor_gate19.sh',
           'experiments/cat_confirmation_gate18_v5.py', 'tests/scientific/test_bell_geometry_tensor_gate19.py',
           'docs/protocols/BELL_GEOMETRY_TENSOR_GATE19_V1.md')


def original():
    return g16.freeze(ROOT / g16.FREEZE, G16_SHA)


def paths(f, native=False):
    old = original()
    p = g16.paths(old, native)
    for new, previous in CONTROLS.items():
        p[new] = p[previous] = Path('/inputs') / new if native else p[previous]
    p['completed_g16'] = Path('/inputs/completed_g16') if native else Path(old['host_output'])
    return p


def archive_receipts(p):
    proof = read(ROOT / G16_RESULTS)
    root = p['completed_g16']
    require(proof['freeze_sha256'] == G16_SHA and digest(root/'freeze.json') == G16_SHA
            and digest(root/'authorization.json') == proof['authorization_sha256'], 'Gate 16 archive differs')
    for phase in (*g16.ARMS, 'held'):
        row = proof['phases'][phase]
        require(row['file_only_verification'] == 'pass' and row['container_absent'], 'Incomplete Gate 16 phase')
        check(root/f'{phase}-exit-code.txt', row['exit_code_file'])
        check(root/f'{phase}-container-absent.txt', row['cleanup_file'])
    analysis = read(check(root/'analysis/artifact-manifest.json', proof['files']['artifact-manifest.json']))
    held = read(check(root/'held/receipt.json', analysis['held_receipt']))
    native = {arm: read(check(root/arm/'recovery.json', analysis['native'][arm])) for arm in g16.ARMS}
    return native, held


def archives(f, p):
    # Gate 16 expects its own recipe names when verifying the historical anchors.
    return g16.archives(original(), p)


def view(p, camera, geometry):
    vertices, _ = g13.g.mesh_arrays(p['oracle']/'geometry/mesh.ply')
    bounds = np.stack([vertices.min(0), vertices.max(0)]).astype(float)
    return g13.view(camera, geometry, p, bounds)


def dataset(f, p, kind, references):
    generation, data = g13.dataset(f, p, kind)
    require(g13.support_identity(data) == f['support'], 'Gate 13 correspondence/target ordering differs')
    g16.directional_data(data, references)
    require(g13.support_identity(data)['observations_and_targets_sha256'] == f['directional_support_sha256'],
            'L1 targets, common support or outgoing rays differ')
    return generation, data


def archived_held(p, light, camera, receipt):
    name = f'{light}-camera-{camera}.npz'
    return numeric(check(p['completed_g16']/'held'/name, receipt['outputs'][name]))


def archived_l1_truth(p, camera):
    name = f'camera-{camera}-relighting.npz'
    archive = read(ROOT/G14_RESULTS)
    return numeric(check(p['relit']/name, archive['files'][name]))


def definition(out):
    from experiments.bell_geometry_tensor_gate19 import trainer_source
    old = original()
    inventory = read(ROOT/PREPARATION)
    require(inventory['gate16_freeze_sha256'] == G16_SHA and inventory['support'] == old['support']
            and len(inventory['compatibility_pixels']) == 24 and inventory['held_observations'] == 19516,
            'Gate 19 prepared support differs')
    resources = dict(old['resources'], whole_seconds=28800, reference_seconds=600, reference_inner_seconds=540,
                     reference_output_bytes=16*1024**2, held_seconds=5400, held_inner_seconds=5340,
                     analysis_seconds=2400)
    arms = {new: dict(old['arms'][previous], protocol=PROTOCOL, geometry='O1',
                       trainer_sha256=sha256(trainer_source().encode()).hexdigest())
            for new, previous in CONTROLS.items()}
    from experiments.cat_diffuse_compatibility_gate18 import DIFFUSE, AZIMUTH_SEED, SPEC_SEED
    return dict(old, protocol=PROTOCOL, host_output=str(out), phases=list(PHASES), arms=arms,
                sources={k:digest(ROOT/k) for k in SOURCES}, resources=resources,
                inventory=item(ROOT/PREPARATION), oracle_controls=CONTROLS,
                directional_support_sha256=inventory['directional_support_sha256'],
                compatibility_diffuse=dict(policy='rotated_azimuth_v1', camera=CAMERA,
                    pixels=inventory['compatibility_pixels'], seed_diffuse=list(range(AZIMUTH_SEED, AZIMUTH_SEED+32)),
                    seed_specular=list(range(SPEC_SEED, SPEC_SEED+32)), diffuse_samples=DIFFUSE,
                    radial_strata_randomized=False),
                training_schedule={a:['L1'] for a in ARMS}, training_exposures={a:5120000 for a in ARMS},
                reference_work=g15.angular_work(24,24,1),
                held_work={light:g15.angular_work(19516,g15.REFINE_HELD,len(roles)) for light,roles in ROLES.items()},
                held_roles={light:list(roles) for light,roles in ROLES.items()})


def freeze(path, sha):
    require(path == ROOT/FREEZE and digest(path) == sha, 'Foreign Gate 19 freeze')
    f = read(path); out = Path(f['host_output'])
    require(out == out.resolve() and out.parent == Path('/home/isavand/paper/evidence')
            and out.name.startswith('bell-geometry-tensor-gate19-v1-') and f == definition(out), 'Gate 19 freeze differs')
    return f


def authorization(f, commit, sha):
    archived_names = {previous:f['arms'][arm] for arm,previous in CONTROLS.items()}
    return dict(g16.authorization(dict(f,arms=archived_names),commit,sha), protocol=PROTOCOL, inventory=f['inventory'],
                training_work={arm:f['arms'][arm]['work'] for arm in ARMS},
                oracle_controls=f['oracle_controls'], compatibility_diffuse=f['compatibility_diffuse'],
                directional_support_sha256=f['directional_support_sha256'], reference_work=f['reference_work'],
                historical_checkpoint_loading=False, reference_training_observations_generated=0,
                oracle_histories_started=0, primary_rays=0, retries=False)
