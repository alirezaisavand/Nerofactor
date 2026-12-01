"""Run the unstarted Cat histories against their explicitly bound v2 reference."""
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import cat_confirmation_gate18_v4 as m
from experiments import cat_confirmation_gate18_v3 as old


def bind(function, **bindings):
    return old.bind(function, m=m, **bindings)


def overlay(function, edits, **bindings):
    return old.overlay(function, edits, m=m, **bindings)


def admitted_reference(f, args, root, verification):
    proof = old.admitted_reference(f, args, root, verification)
    m.require(proof['source']['freeze_sha256'] == f['reference_freeze_sha256'],
              'Cat archived generation freeze differs from the training binding')
    return proof


class Acquisition(old.Acquisition):
    freeze = staticmethod(m.freeze)
    ADMISSION = m.PROTOCOL + '-archived-reference'
    runtime = bind(old.Acquisition.runtime, admitted_reference=admitted_reference)
    dataset = bind(old.Acquisition.dataset, admitted_reference=admitted_reference)


train_arm = bind(old.train_arm, overlay=overlay, Acquisition=Acquisition)
verify_training = bind(old.verify_training, overlay=overlay)
verify_held = bind(old.verify_held, overlay=overlay)
analyze = bind(old.analyze, overlay=overlay, admitted_reference=admitted_reference,
               verify_training=verify_training, verify_held=verify_held)

main = overlay(old.main, (
    ("'Exact separate Cat v3 approval required'", "'Exact separate Cat v4 approval required'"),
    ("'Fresh Cat v3 output required'", "'Fresh Cat v4 output required'"),
    ("'Foreign Cat v3 batch'", "'Foreign Cat v4 batch'"),
    ("f'Cat Gate 18 v3 {args.phase} completed'", "f'Cat Gate 18 v4 {args.phase} completed'"),
), bind=bind, train_arm=train_arm, verify_training=verify_training, verify_held=verify_held,
   analyze=analyze, admitted_reference=admitted_reference)


if __name__ == '__main__':
    from experiments.donut_reconstructed_geometry_v1 import interrupted
    signal.signal(signal.SIGTERM, interrupted)
    main()
