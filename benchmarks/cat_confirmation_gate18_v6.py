"""Bind the Cat evaluation writer repair to the unchanged v5 experiment."""
from hashlib import sha256
from pathlib import Path

from benchmarks import cat_confirmation_gate18_v5 as v5

ROOT = v5.ROOT
PROTOCOL = 'cat-independent-material-confirmation-gate18-v6'
FREEZE = 'docs/protocols/CAT_INDEPENDENT_CONFIRMATION_GATE18_V6.freeze.json'
V5_SHA = '0c68743ec98faf148ba4fcd02ded5686ffba68a0d83f4ebd131433a223aae0cc'
FAILURE = 'docs/results/publication_gate18/launch-failure-v5/failure.json'
SOURCES = (v5.FREEZE, FAILURE, 'benchmarks/cat_confirmation_gate18_v6.py',
           'experiments/cat_confirmation_gate18_v6.py', 'experiments/run_cat_confirmation_gate18_v6.sh',
           'tests/scientific/test_cat_confirmation_gate18_v6.py',
           'docs/protocols/CAT_INDEPENDENT_CONFIRMATION_GATE18_V6.md')


def __getattr__(name):
    return getattr(v5, name)


def original():
    return v5.freeze(ROOT / v5.FREEZE, V5_SHA)


def trainer_source(arm):
    source = v5.trainer_source(arm)
    if arm != v5.K1:
        return source
    from experiments.bell_tensor_gate16_v2 import replace

    return replace(source, (
        ('        initial=acquisition.initial_identity(shader,SHADER,expected_initial,state_hash,torch)',
         "        initial=dict(state_sha256=state_hash(shader),variant='A_corrected_core_v1',seed=POLICY['seed'])\n"
         "        require(initial==expected_initial,'Full Cat K1 initial weights and signature differ from the admitted anchor')"),
        ("            require(initial['anchor_projection_sha256']==json.loads(args.arm_initial.read_text())['state_sha256'],\n"
         "                    'Fresh numerical weights or buffers differ from the historical anchor')",
         "            require(initial==json.loads(args.arm_initial.read_text()),\n"
         "                    'Fresh Cat K1 arm weights and signature differ from the historical anchor')"),
    ))


def definition(out):
    old = original()
    failure = v5.read(ROOT / FAILURE)
    v5.require(failure['freeze_sha256'] == V5_SHA and failure['source_output'] == old['host_output']
               and failure['status'] == 'stopped_at_step_zero_evaluation_draw_capture'
               and failure['optimizer_returns'] == 0 and failure['container_absent']
               and failure['native_compatibility']['passed'] and failure['paired_initial_gate']['passed']
               and failure['physical_tensor_admission_passed'], 'Unexpected Cat v5 failure record')
    v5.require(old['construction_shader'] == v5.g16.g15.parent.old.SHADER
               and old['base_initial'] == old['arms'][v5.K1]['initial'],
               'Cat K1 construction or full-state anchor differs')
    return dict(old, protocol=PROTOCOL, host_output=str(out), failed_v5=old['host_output'],
                evaluation_writer_failure=v5.item(ROOT / FAILURE),
                arms={arm: dict(recipe, protocol=PROTOCOL, trainer_sha256=sha256(trainer_source(arm).encode()).hexdigest())
                      for arm, recipe in old['arms'].items()},
                sources={name: v5.digest(ROOT / name) for name in SOURCES})


def freeze(path, sha):
    v5.require(path == ROOT / FREEZE and v5.digest(path) == sha, 'Foreign Cat Gate 18 v6 freeze')
    f = v5.read(path)
    out = Path(f['host_output'])
    v5.require(out.resolve() == out and out.parent == Path('/home/isavand/paper/evidence')
               and out.name.startswith('cat-confirmation-gate18-v6-') and f == definition(out),
               'Cat v6 freeze differs')
    return f


def authorization(f, commit, sha):
    return dict(v5.authorization(f, commit, sha), protocol=PROTOCOL,
                evaluation_writer_failure=f['evaluation_writer_failure'])


def paths(f, native=False):
    return dict(v5.paths(f, native), failed_v5=Path('/inputs/failed_v5') if native else Path(f['failed_v5']))


def ensure_inputs(f, p):
    inv = v5.ensure_inputs(f, p)
    failure = v5.read(v5.check(ROOT / FAILURE, f['evaluation_writer_failure']))
    for name, identity in failure['artifacts'].items():
        v5.check(p['failed_v5'] / name, identity)
    return inv
