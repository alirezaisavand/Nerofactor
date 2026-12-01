import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import cat_confirmation_gate18_v4 as m
from experiments import bell_illumination_reference_gate15 as reference
from experiments import cat_confirmation_gate18_v4 as run
from infrastructure.signatures import SignatureError


@pytest.fixture(scope='module')
def plan():
    path = m.ROOT / m.FREEZE
    sha = m.digest(path)
    return m.freeze(path, sha), sha


def test_repair_changes_only_execution_and_reference_identities(plan):
    f, _ = plan
    old = m.v3.freeze(m.ROOT / m.v3.FREEZE, m.V3_SHA)
    assert set(f) - set(old) == {'failed_v3', 'previous_failure', 'reference_freeze_sha256'}
    for key in set(old) - {'protocol', 'sources', 'host_output', 'arms'}:
        assert f[key] == old[key], key
    for arm in m.ARMS:
        assert f['arms'][arm] == dict(old['arms'][arm], protocol=m.PROTOCOL)
    for entry in (run.train_arm, run.verify_training, run.verify_held, run.analyze):
        assert entry().__globals__['m'] is m
    assert run.Acquisition.freeze is m.freeze
    with pytest.raises(SignatureError, match='Foreign Cat Gate 18 v4 freeze'):
        run.Acquisition.freeze(m.ROOT / m.v3.FREEZE, m.V3_SHA)
    m.ensure_inputs(f, m.paths(f))


class ReachedGeometry(Exception):
    """Stop after reference handoff and before any geometry or model work."""


@pytest.mark.parametrize(('arm', 'binding'), [
    ('Final-Chart', 'valid'), ('Final-Ambient', 'valid'), ('K1', 'valid'),
    ('Final-Chart', 'v3'), ('Final-Chart', 'foreign'),
])
def test_actual_generated_trainer_reference_handoff(plan, arm, binding, tmp_path, monkeypatch):
    f, sha = plan
    protocol, entry = m, run
    if binding == 'v3':
        protocol, entry = m.v3, run.old
        sha = m.V3_SHA
        f = protocol.freeze(protocol.ROOT / protocol.FREEZE, sha)
    p = protocol.paths(f)
    root = m.archived_root(p)
    auth = tmp_path / 'test-authorization.json'
    commit = '0' * 40
    m.write(auth, protocol.authorization(f, commit, sha))
    args = SimpleNamespace(phase=arm, commit=commit, freeze_sha256=sha, authorization=auth,
                           authorization_sha256=m.digest(auth),
                           reference_verification_sha256=f['reference_admission']['sha256'])
    # The fixture borrows saved read-only evidence outside Docker. Emulate only
    # the mount gates, then run the real admission, dataset and generated trainer.
    monkeypatch.setattr(reference, 'validate_runtime', lambda paths: None)
    statvfs = os.statvfs
    monkeypatch.setattr(os, 'statvfs', lambda path: SimpleNamespace(f_flag=os.ST_RDONLY)
                        if Path(path) == root else statvfs(path))

    class Probe(entry.Acquisition):
        def dataset(self, *inputs):
            receipt, data = super().dataset(*inputs)
            if binding == 'foreign':
                receipt = dict(receipt, freeze_sha256=sha)
            return receipt, data

        def geometry(self, freeze, path):
            assert freeze['reference_freeze_sha256'] == m.v3.V2_SHA
            raise ReachedGeometry

    train = entry.bind(entry.train_arm, Acquisition=Probe)()
    if binding == 'valid':
        with pytest.raises(ReachedGeometry):
            train(f, args, p)
    else:
        with pytest.raises(SignatureError, match='Reference does not match the explicitly bound generation freeze'):
            train(f, args, p)
    assert not args.output.exists()
