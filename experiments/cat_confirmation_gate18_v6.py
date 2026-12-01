"""Use the admitted Cat per-view counts in the inherited evaluation writer."""
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import cat_confirmation_gate18_v6 as m
from experiments import cat_confirmation_gate18_v3 as archived
from experiments import cat_confirmation_gate18_v5 as previous
from experiments import train_bell_material_geometry_gate13 as bell_writer
from experiments.cat_confirmation_gate18_v4 import admitted_reference
from experiments.donut_reconstructed_geometry_v1 import interrupted


def bind(function, **bindings):
    return archived.bind(function, m=m, **bindings)


def overlay(function, edits, **bindings):
    return archived.overlay(function, edits, m=m, **bindings)


write_evaluation_draws = overlay(bell_writer.Acquisition.evaluation_draws, (
    ("n=next(x['common'] for x in self.f['support']['cameras'] if x['camera']==camera)",
     "n=self.evaluation_point_count(camera)"),
))


class Acquisition(previous.Acquisition):
    freeze = staticmethod(m.freeze)
    ADMISSION = m.PROTOCOL + '-archived-reference'
    runtime = bind(previous.Acquisition.runtime)

    def evaluation_point_count(self, camera):
        count = self.f['support']['view_counts'][m.PANEL.index(camera)]
        view = self.views[camera]
        m.require(len(view['pixel_indices']) == count and int(view['shader_valid'].sum()) == count,
                  'Cat evaluation draw support differs from the admitted view count')
        return count

    def evaluation_draws(self, step, camera, indices, draws):
        write_evaluation_draws(self, step, camera, indices, draws)
        if self.draw_buffer is None:
            self.storage.file(self.args.output / 'native-draws' / f'step-{step:05d}-camera-{camera}.npz')


train_arm = bind(previous.train_arm, bind=bind, overlay=overlay, Acquisition=Acquisition)


def training_overlay(function, edits, **bindings):
    return overlay(function, (*edits, (
        "        valid_record(r['initial'],m.read(p[m.K1]))",
        "        m.require(r['initial']==m.read(root/'initial.json')==m.read(p[m.K1])==m.read(p['initial']),\n"
        "                  'Cat K1 full initialization identity differs')",
    )), **bindings)


verify_training = bind(previous.verify_training, bind=bind, overlay=training_overlay)
verify_held = bind(archived.verify_held, overlay=overlay)
analyze = bind(archived.analyze, overlay=overlay, admitted_reference=admitted_reference,
               verify_training=verify_training, verify_held=verify_held)
main = overlay(archived.main, (
    ("'Exact separate Cat v3 approval required'", "'Exact separate Cat v6 approval required'"),
    ("'Fresh Cat v3 output required'", "'Fresh Cat v6 output required'"),
    ("'Foreign Cat v3 batch'", "'Foreign Cat v6 batch'"),
    ("f'Cat Gate 18 v3 {args.phase} completed'", "f'Cat Gate 18 v6 {args.phase} completed'"),
), bind=bind, train_arm=train_arm, verify_training=verify_training, verify_held=verify_held,
   analyze=analyze, admitted_reference=admitted_reference)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupted)
    main()
