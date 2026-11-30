"""Gate 13 v2 trainer with output accounting at artifact writes."""
from contextlib import contextmanager
from pathlib import Path
import signal
import sys
from types import FunctionType

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_material_geometry_gate13_v3 as m
from experiments import train_bell_material_geometry_gate13_v2 as parent
from infrastructure.bell_material_storage_gate13 import OutputBytes


def trainer_source():
    code = parent.trainer_source()
    changes = [
        ("    report=dict(schema_version=1", "    storage=acquisition.storage\n    report=dict(schema_version=1"),
        ("        require(sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())<limits['output_bytes'],'Owned output cap reached')",
         "        storage.check()"),
        ("        p=args.output/'progress.next';p.write_text(json.dumps(report,indent=2,allow_nan=False)+'\\n');p.replace(args.output/'progress.json')",
         "        storage.progress(report)"),
        ("        json_new(args.output/'initial.json',initial);report['initial']=initial",
         "        storage.json(args.output/'initial.json',initial);report['initial']=initial\n        storage.reconcile()"),
        ("        np.savez_compressed(args.output/'native-reference-gate.npz',", "        acquisition.save_npz(args.output/'native-reference-gate.npz',"),
        ("                    write_view(destination/('camera-%d'%camera),arrays,view_identity,np)",
         "                    directory=destination/('camera-%d'%camera)\n                    write_view(directory,arrays,view_identity,np)\n                    storage.view(directory)"),
        ("                    np.savez_compressed(destination/('camera-%d-errors.npz'%camera),",
         "                    acquisition.save_npz(destination/('camera-%d-errors.npz'%camera),"),
        ("                np.savez_compressed(destination/'illumination.npz',", "                acquisition.save_npz(destination/'illumination.npz',"),
        ("                preview=illumination_preview(destination/'illumination-preview.png',light)",
         "                preview=illumination_preview(destination/'illumination-preview.png',light)\n                storage.file(destination/'illumination-preview.png')"),
        ("                json_new(destination/'metrics.json',metrics)", "                storage.json(destination/'metrics.json',metrics)"),
        ("            progress()\n        def work():", "            progress()\n            storage.reconcile()\n        def work():"),
        ("                with (args.output/'training.jsonl').open('x') as log:",
         "                with storage.training_log(args.output/'training.jsonl') as log:"),
        ("                        optimizer.zero_grad();lr=schedule(optimizer,step)",
         "                        storage.file(acquisition.record.path)\n                        optimizer.zero_grad();lr=schedule(optimizer,step)"),
        ("                            torch.save(saved,checkpoint)", "                            torch.save(saved,checkpoint)\n                            storage.file(checkpoint)"),
        ("""        report.update(status='complete',scientific_work_complete=True)
        report['outputs']={p.relative_to(args.output).as_posix():dict(bytes=p.stat().st_size,sha256=digest(p))
            for p in args.output.rglob('*') if p.is_file() and p.name not in ('progress.json','progress.next')}""",
         """        storage.reconcile()
        report['outputs']={p.as_posix():dict(bytes=size,sha256=digest(args.output/p))
            for p,size in storage.sizes.items() if p.name not in ('progress.json','progress.next')}
        report.update(status='complete',scientific_work_complete=True)"""),
        ("        json_new(args.output/'recovery.json',report)", "        storage.receipt(report)"),
    ]
    for old, new in changes:
        m.require(code.count(old) == 1, f'Expected one Gate 13 output accounting site: {old}')
        code = code.replace(old, new, 1)
    return code


class Acquisition(parent.Acquisition):
    freeze = staticmethod(m.freeze)
    runtime = FunctionType(parent.Acquisition.runtime.__code__,
                           dict(parent.Acquisition.runtime.__globals__, m=m))

    def __init__(self, f, p, args):
        super().__init__(f, p, args)
        self.storage = OutputBytes(args.output, f['resources']['output_bytes_per_arm'])

    def initial_identity(self, *args):
        result = super().initial_identity(*args)
        self.storage.file(self.args.output / 'initialization-witness.json')
        return result

    def save_npz(self, path, **arrays):
        np.savez_compressed(path, **arrays)
        self.storage.file(path)

    def fit_pool(self, data):
        pool = super().fit_pool(data)
        self.storage.file(self.record.path)
        self.storage.file(self.sampling.path)
        return pool

    @contextmanager
    def sampling_step(self, step, torch):
        with super().sampling_step(step, torch):
            yield
        # The existing tape writer has flushed before the pending optimizer return.
        self.storage.file(self.sampling.path)

    def sampling_complete(self):
        super().sampling_complete()
        self.storage.file(self.args.output / 'observer-cost.json')

    def evaluation_draws(self, step, camera, indices, draws):
        super().evaluation_draws(step, camera, indices, draws)
        if self.draw_buffer is None:
            self.storage.file(self.args.output / 'native-draws' / f'step-{step:05d}-camera-{camera}.npz')


main = FunctionType(parent.main.__code__, dict(parent.main.__globals__, m=m,
                                               Acquisition=Acquisition, trainer_source=trainer_source))

if __name__ == '__main__':
    from experiments.donut_reconstructed_geometry_v1 import interrupted
    signal.signal(signal.SIGTERM, interrupted)
    main()
