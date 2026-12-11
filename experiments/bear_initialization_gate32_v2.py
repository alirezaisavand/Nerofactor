"""Gate 32 metadata-staging correction. The geometry and scoring entry are unchanged."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import bear_initialization_gate32 as core

FREEZE = 'docs/protocols/BEAR_INITIALIZATION_GATE32_V2.freeze.json'
PROTOCOL = 'bear-initialization-gate32-v2'

if __name__ == '__mp_main__':
    from infrastructure.bell_geometry_workers_v2 import bootstrap_geometry_worker
    bootstrap_geometry_worker()

@contextmanager
def binding():
    with patch.object(core,'FREEZE',FREEZE), patch.object(core,'PROTOCOL',PROTOCOL):
        yield


def plan(sha):
    with binding():
        return core.plan(sha)


def authorization(f, commit, sha):
    with binding():
        return core.authorization(f,commit,sha)


if __name__ == '__main__':
    with binding():
        core.main()
