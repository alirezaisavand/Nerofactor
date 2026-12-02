"""Versioned acquisition continuation through the accepted G lifecycle."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
if __name__=='__mp_main__':
    from infrastructure.bell_geometry_workers_v2 import bootstrap_geometry_worker
    bootstrap_geometry_worker()

from benchmarks import bell_practical_gate22_v2 as b
from experiments import bell_practical_gate22 as previous
from experiments import bell_practical_acquisition_gate22_v2 as acquisition


def main():
    with patch.object(previous,'b',b), patch.object(previous,'acquisition',acquisition):
        previous.main()


if __name__=='__main__':
    main()
