"""CPU regression tests for the two Gate 13 execution blockers."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.train_bell_material_geometry_gate13_v3 import trainer_source
from infrastructure.bell_material_storage_gate13 import OutputBytes
from infrastructure.bell_orientation_replay_gate13 import OrientationReplay


class StorageTests(unittest.TestCase):
    def test_buffered_log_and_replaced_progress_reconcile(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            ledger = OutputBytes(root, 4096)
            ledger.progress({'step': 0, 'message': 'longer'})
            ledger.progress({'step': 1})
            with ledger.training_log(root/'training.jsonl') as log:
                log.write('μ\n')
                self.assertEqual(ledger.total, (root/'progress.json').stat().st_size + 3)
                log.flush()
                ledger.reconcile()
            ledger.receipt({'status': 'complete'})
            self.assertEqual(ledger.total, sum(p.stat().st_size for p in root.iterdir()))

    def test_cap_rejects_write_including_progress_replacement_peak(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            ledger = OutputBytes(root, 40)
            ledger.progress({'step': 1})
            with self.assertRaisesRegex(ValueError, 'output cap'):
                ledger.progress({'step': 2, 'value': 'x'*20})
            self.assertFalse((root/'progress.next').exists())
            with ledger.training_log(root/'training.jsonl') as log:
                with self.assertRaisesRegex(ValueError, 'output cap'):
                    log.write('x'*40)
            self.assertEqual((root/'training.jsonl').stat().st_size, 0)

    def test_completed_writer_cap_and_untracked_output_fail_closed(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            ledger = OutputBytes(root, 8)
            path = root/'binary'
            path.write_bytes(b'x'*8)
            with self.assertRaisesRegex(ValueError, 'ledger differs'):
                ledger.reconcile()
            with self.assertRaisesRegex(ValueError, 'output cap'):
                ledger.file(path)

    def test_compiled_trainer_uses_reconciliation_only_at_boundaries(self):
        code = trainer_source()
        compile(code, 'gate13-v3-fixture', 'exec')
        self.assertNotIn("args.output.rglob('*')", code)
        self.assertEqual(code.count("storage.reconcile()"), 3)
        self.assertIn("storage.file(checkpoint)", code)
        self.assertIn("storage.reconcile()", code)


class AngularTests(unittest.TestCase):
    def test_conditioned_replay_keeps_original_angles(self):
        replay = OrientationReplay()
        saved = np.array([.004847420461258361, 60.])
        dot = np.array([.9999999964211281, .5])
        replayed = np.degrees(np.arccos(dot))
        replay.check(saved, replayed, dot)
        self.assertEqual(replay.conditioned, 1)
        self.assertEqual(saved[0], .004847420461258361)

    def test_wrong_director_and_nonfinite_angle_fail(self):
        replay = OrientationReplay()
        for angle in (.01, 91., np.nan):
            with self.subTest(angle=angle), self.assertRaises(ValueError):
                replay.check(np.array([angle]), np.array([0.]), np.array([1.]))


if __name__ == '__main__':
    unittest.main()
