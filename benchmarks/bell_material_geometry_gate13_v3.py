"""Fresh Gate 13 pair with the v2 scientific protocol and resource limits."""
from hashlib import sha256
from pathlib import Path
from types import FunctionType

from benchmarks import bell_material_geometry_gate13_v2 as prior
from infrastructure.bell_orientation_replay_gate13 import ANGLE_ATOL, DOT_ATOL

PROTOCOL = 'bell-authenticated-O1-known-light-material-gate13-v3'
FREEZE = 'docs/protocols/BELL_MATCHED_MATERIAL_GATE13_V3.freeze.json'
V2_SHA = '3a91ed2ef74e013dc579789a54d95a44f45623d0912868ee353f484d9627e64e'
TIMEOUT = 'docs/results/publication_gate13/timeout-v2/publication-manifest.json'
PREFIX = 'docs/results/publication_gate13/repair-v3/'
SOURCES = (*prior.SOURCES, prior.FREEZE, TIMEOUT,
    'infrastructure/bell_material_storage_gate13.py',
    'infrastructure/bell_orientation_replay_gate13.py',
    'benchmarks/bell_material_geometry_gate13_v3.py',
    'experiments/train_bell_material_geometry_gate13_v3.py',
    'experiments/analyze_bell_material_geometry_gate13_v3.py',
    'experiments/run_bell_material_geometry_gate13_v3.sh',
    'experiments/check_bell_material_gate13_repair.py',
    'tests/scientific/test_bell_material_geometry_gate13_v3.py',
    'docs/protocols/BELL_MATCHED_MATERIAL_GATE13_V3.md',
    'docs/RESEARCH_BACKLOG_GATE13.md', PREFIX+'offline-checks.json')


def __getattr__(name):
    return getattr(prior, name)


def definition(output):
    from experiments.train_bell_material_geometry_gate13_v3 import trainer_source

    # Validate the prior freeze itself rather than trusting values copied out of it.
    frozen = prior.freeze(prior.ROOT/prior.FREEZE, V2_SHA)
    frozen.update(protocol=PROTOCOL, host_output=str(output), prior_timeout=prior.item(prior.ROOT/TIMEOUT),
                  prior_v2_freeze_sha256=V2_SHA,
                  storage_accounting='write-boundary logical bytes, exact reconciliation after initialization, each saved state and at receipt',
                  orientation_replay=dict(original_degrees_atol=ANGLE_ATOL, absolute_float64_cosine_atol=DOT_ATOL,
                                          fallback='saved angle cosine vs replayed clipped absolute major-axis dot',
                                          eligibility='exact', reported_receiving_angles='original native saved values'),
                  sources={name:prior.digest(prior.ROOT/name) for name in SOURCES})
    overlay_sha = sha256(trainer_source().encode()).hexdigest()
    for arm in frozen['arms'].values():
        arm.update(protocol=PROTOCOL, trainer_sha256=overlay_sha)
    return frozen


def freeze(path, digest):
    prior.require(path == prior.ROOT/FREEZE and prior.digest(path) == digest, 'Gate 13 v3 freeze differs')
    data = prior.read(path)
    output = Path(data['host_output'])
    prior.require(output.resolve() == output and output.parent == Path('/home/isavand/paper/evidence') and
                  output.name.startswith('bell-material-gate13-v3-') and data == definition(output),
                  'Gate 13 v3 definition differs')
    return data


def authorization(f, commit, digest):
    return dict(prior.authorization(f, commit, digest), protocol=PROTOCOL,
                storage_accounting=f['storage_accounting'], orientation_replay=f['orientation_replay'],
                prior_timeout=f['prior_timeout'])


_completed = FunctionType(prior.completed.__code__, dict(prior.completed.__globals__, PROTOCOL=PROTOCOL))


def completed(batch, arm, f, commit, digest, auth_sha):
    receipt = _completed(batch, arm, f, commit, digest, auth_sha)
    ledger = receipt['storage_accounting']
    root = batch/arm
    recorded = sum(v['bytes'] for v in receipt['outputs'].values()) + (root/'progress.json').stat().st_size
    limit = f['resources']['output_bytes_per_arm']
    prior.require(ledger['full_reconciliations'] == len(prior.STEPS) + 2 and
                  ledger['bytes_before_receipt'] == recorded <= ledger['peak_observed_bytes'] < limit and
                  recorded + (root/'recovery.json').stat().st_size < limit and not (root/'progress.next').exists(),
                  'Final owned-output accounting differs')
    return receipt
