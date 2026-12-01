"""Bind the admitted Cat reference's generation freeze to the remaining work."""
from pathlib import Path

from benchmarks import cat_confirmation_gate18_v3 as v3

ROOT = v3.ROOT
PROTOCOL = 'cat-independent-material-confirmation-gate18-v4'
FREEZE = 'docs/protocols/CAT_INDEPENDENT_CONFIRMATION_GATE18_V4.freeze.json'
FAILURE = 'docs/results/publication_gate18/launch-failure-v3/failure.json'
V3_SHA = 'f77eca980da5d80805c91e2ee29433d3003f87ba9d1d6272ea0033b0fcbd97f7'
SOURCES = (
    v3.FREEZE, FAILURE, 'benchmarks/cat_confirmation_gate18_v4.py',
    'experiments/cat_confirmation_gate18_v4.py', 'experiments/run_cat_confirmation_gate18_v4.sh',
    'tests/scientific/test_cat_confirmation_gate18_v4.py',
    'docs/protocols/CAT_INDEPENDENT_CONFIRMATION_GATE18_V4.md',
)


def __getattr__(name):
    return getattr(v3, name)


def definition(out):
    old = v3.freeze(ROOT / v3.FREEZE, V3_SHA)
    failure = v3.read(ROOT / FAILURE)
    admission = v3.read(v3.check(ROOT / v3.ADMISSION, old['reference_admission']))
    generation = admission['source']['freeze_sha256']
    v3.require(generation == admission['freeze_sha256'] == v3.V2_SHA
               and admission['reference_receipt'] == failure['reference_receipt']
               and failure['reference_generation_freeze_sha256'] == generation
               and failure['freeze_sha256'] == V3_SHA
               and failure['prior_output'] == old['host_output']
               and failure['optimizer_returns'] == failure['native_models_constructed'] == 0,
               'Cat reference or previous launch identity differs')
    return dict(old, protocol=PROTOCOL, host_output=str(out),
                reference_freeze_sha256=generation, failed_v3=old['host_output'],
                previous_failure=v3.item(ROOT / FAILURE),
                arms={arm: dict(recipe, protocol=PROTOCOL) for arm, recipe in old['arms'].items()},
                sources={name: v3.digest(ROOT / name) for name in SOURCES})


def freeze(path, sha):
    v3.require(path == ROOT / FREEZE and v3.digest(path) == sha, 'Foreign Cat Gate 18 v4 freeze')
    f = v3.read(path)
    out = Path(f['host_output'])
    v3.require(out.resolve() == out and out.parent == Path('/home/isavand/paper/evidence')
               and out.name.startswith('cat-confirmation-gate18-v4-') and f == definition(out),
               'Cat v4 freeze differs')
    return f


def authorization(f, commit, sha):
    return dict(v3.authorization(f, commit, sha), protocol=PROTOCOL,
                reference_freeze_sha256=f['reference_freeze_sha256'], previous_failure=f['previous_failure'])


def paths(f, native=False):
    return dict(v3.paths(f, native), failed_v3=Path('/inputs/failed_v3') if native else Path(f['failed_v3']))


def ensure_inputs(f, p):
    inv = v3.ensure_inputs(f, p)
    failure = v3.read(v3.check(ROOT / FAILURE, f['previous_failure']))
    for name, identity in failure['artifacts'].items():
        v3.check(p['failed_v3'] / name, identity)
    return inv
