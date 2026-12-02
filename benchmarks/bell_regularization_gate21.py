"""Freeze a single Ambient objective ablation against verified Gate 20 evidence."""
from pathlib import Path
from types import FunctionType

from benchmarks import bell_joint_gate20 as original
from benchmarks import bell_joint_gate20_v2 as completed

ROOT, read, item, check, digest, require = (
    original.ROOT, original.read, original.item, original.check, original.digest, original.require)
AMBIENT = original.AMBIENT  # Keep the native recipe ID for initialization and tapes.
ARMS = (AMBIENT,)
PHASES = (AMBIENT, 'held')
ROLES = tuple(f'{AMBIENT}/{light}' for light in original.LIGHTS)
PROTOCOL = 'bell-joint-diffuse-white-gate21-v1'
REGULARIZATION = 'legacy_scalar_energy_specular_no_white_no_surface_Q_v1'
TERMS = ['RGB_loss', 'material_prior']
FREEZE = 'docs/protocols/BELL_REGULARIZATION_GATE21_V1.freeze.json'
PROOF = 'docs/results/publication_gate20/complete-v2/publication-manifest.json'
G20_SHA = '785c3ee353d4cc69513cbe3572719715e7a56774bc996375d03a60d3c7e1b299'
G20_COMMIT = '057ad81af5a1afff126f7282b9140870c1f73597'
SOURCES = (
    completed.FREEZE, PROOF, 'benchmarks/bell_regularization_gate21.py',
    'experiments/bell_regularization_gate21.py', 'experiments/analyze_bell_regularization_gate21.py',
    'experiments/run_bell_regularization_gate21.sh', 'tests/scientific/test_bell_regularization_gate21.py',
    'docs/protocols/BELL_REGULARIZATION_GATE21_V1.md',
)


def __getattr__(name):
    return getattr(original, name)


def work(points, refinements):
    budget = original.g15.angular_work(points, refinements, len(ARMS))
    rays = budget['shadow_directions']
    return dict(budget, environment_point_directions=2*rays,
                learned_environment_point_directions=rays, component_point_directions=len(ROLES)*rays)


def definition(out):
    from experiments.bell_regularization_gate21 import trainer_source

    past = completed.v1()
    continuation = completed.freeze(ROOT/completed.FREEZE, G20_SHA)
    proof = read(ROOT/PROOF)
    archive = continuation['archived_ambient']
    require(proof['status']=='verified_complete' and proof['primary_step']==10000
            and proof['source_commit']==G20_COMMIT and proof['freeze_sha256']==G20_SHA
            and proof['runtime_image']==past['image']
            and proof['external_batch_path']==continuation['host_output']
            and proof['archived_joint_ambient']==archive
            and proof['phases'][AMBIENT]['receipt']==archive['completion_receipt']
            and proof['endpoint_origins'][AMBIENT]==dict(archive['identity'], protocol=original.PROTOCOL),
            'Expected the verified Gate 20 free-light Ambient history and held evaluation')
    control = dict(path=proof['external_batch_path'], manifest=item(ROOT/PROOF),
                   identity=proof['phases']['held']['identity'], held_receipt=proof['phases']['held']['receipt'],
                   summary=proof['large_numeric_outputs']['summary.json'])
    arm = dict(past['arms'][AMBIENT], protocol=PROTOCOL, trainer_sha256=trainer_source_digest(trainer_source),
               diffuse_white_in_objective=False, diffuse_white_diagnostic_coefficient=.01)
    resources = dict(past['resources'], whole_seconds=21000, held_seconds=7200, held_inner_seconds=7140,
                     batch_output_bytes=9*1024**3)
    return dict(past, protocol=PROTOCOL, host_output=str(out), phases=list(PHASES), arms={AMBIENT:arm},
                training_schedule={AMBIENT:past['training_schedule'][AMBIENT]},
                training_exposures={AMBIENT:past['training_exposures'][AMBIENT]},
                held_roles=list(ROLES), held_work=work(19516,original.g15.REFINE_HELD),
                light_reload_map_directions=32768, resources=resources, control=control, archived_ambient=archive,
                sources=dict(past['sources'], **{name:digest(ROOT/name) for name in (*completed.SOURCES,*SOURCES)}))


def trainer_source_digest(source):
    from hashlib import sha256
    return sha256(source(AMBIENT).encode()).hexdigest()


def freeze(path, sha):
    require(path==ROOT/FREEZE and digest(path)==sha, 'Foreign Gate 21 freeze path or digest')
    f = read(path)
    out = Path(f['host_output'])
    require(out==out.resolve() and out.parent==Path('/home/isavand/paper/evidence')
            and out.name.startswith('bell-regularization-gate21-v1-') and f==definition(out),
            'Gate 21 definition differs')
    return f


def paths(f, native=False):
    return dict(completed.paths(f,native),
                gate20_v2=Path('/inputs/gate20_v2' if native else f['control']['path']))


def authorization(f, commit, sha):
    namespace = dict(original.authorization.__globals__, ARMS=ARMS, PROTOCOL=PROTOCOL)
    common = FunctionType(original.authorization.__code__, namespace)(f,commit,sha)
    return dict(common, control=f['control'], control_training=f['archived_ambient']['identity'],
                optimizer_updates=10000, control_optimizer_updates=0, objective_terms=TERMS,
                diffuse_white_diagnostic_coefficient=.01,
                CPU_pickle='Only five newly emitted candidate checkpoints at 2k/4k/6k/8k/10k')


def control_receipts(f, p):
    training = completed.archived_ambient(f,p,check_endpoint_files=True)
    root = p['gate20_v2']
    control = f['control']
    held = read(check(root/'held/receipt.json',control['held_receipt']))
    require(held['status']=='complete' and held['cleanup_verified']
            and held['endpoint_origins'][AMBIENT]==dict(f['archived_ambient']['identity'],protocol=original.PROTOCOL)
            and held['endpoint_receipts'][AMBIENT]==f['archived_ambient']['completion_receipt']
            and all(held[k]==v for k,v in control['identity'].items())
            and held['roles']==list(original.ROLES) and training['diffuse_white_in_objective'] is True,
            'Wrong Gate 20 held or training comparator')
    check(root/'analysis/summary.json',control['summary'])
    return training, held
