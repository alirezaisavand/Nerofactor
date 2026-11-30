"""Gate 14 relighting with the Gate 6 capture axes adapted at the boundary."""
from pathlib import Path

import numpy as np

from benchmarks import bell_relight_gate14 as base

PROTOCOL = 'bell-unseen-light-geometry-material-gate14-v2'
FREEZE = 'docs/protocols/BELL_UNSEEN_RELIGHT_GATE14_V2.freeze.json'
V1_SHA = '31bf9a2a691fb0160d8ef3d73298836e8380801609c6e988adf498b0003699c1'
FAILURE = 'docs/results/publication_gate14/failure-v1/artifact-manifest.json'
SOURCES = (*base.SOURCES, base.FREEZE, FAILURE,
           'benchmarks/bell_relight_gate14_v2.py', 'experiments/bell_relight_gate14_v2.py',
           'experiments/run_bell_relight_gate14_v2.sh', 'tests/scientific/test_bell_relight_gate14_v2.py',
           'docs/protocols/BELL_UNSEEN_RELIGHT_GATE14_V2.md')


def __getattr__(name):
    return getattr(base, name)


def definition(output):
    base.freeze(V1_SHA)
    f = base.definition(output)
    f.update(protocol=PROTOCOL, prior_freeze_sha256=V1_SHA, prior_failure=base.item(base.ROOT/FAILURE),
             capture_axis_order=['pixel','role','component','channel'],
             sources={name:base.digest(base.ROOT/name) for name in SOURCES})
    return f


def freeze(sha):
    path = base.ROOT/FREEZE
    base.require(base.digest(path) == sha, 'Gate 14 v2 freeze SHA differs')
    f = base.read(path)
    out = Path(f['host_output'])
    base.require(out.resolve() == out and out.parent == Path('/home/isavand/paper/evidence')
                 and out.name.startswith('bell-relight-gate14-v2-') and f == definition(out),
                 'Gate 14 v2 freeze differs')
    return f


def authorization(f, commit, sha):
    return dict(base.authorization(f, commit, sha), protocol=PROTOCOL,
                prior_failure=f['prior_failure'], capture_axis_order=f['capture_axis_order'])


def integrator():
    integrate = base.integrator()

    def pixel_major_capture(view, materials, rows, grid, tracer, torch, charge):
        record = integrate(view, materials, rows, grid, tracer, torch, charge)
        components = record['components']
        base.require(components.shape == (len(base.MATERIALS), len(rows), 3, 3),
                     f'Unexpected Gate 6 role-major capture shape {components.shape}')
        return dict(record, components=np.moveaxis(components, 0, 1))

    return pixel_major_capture
