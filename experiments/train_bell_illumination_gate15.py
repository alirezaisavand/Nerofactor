"""Route the frozen Gate 13 K1 loop to the active known light and target."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import signal
import sys
from types import FunctionType

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_illumination_gate15 as m
from benchmarks.donut_recovery_v1 import numeric
from experiments import train_bell_material_geometry_gate13_v3 as parent
from infrastructure.bell_material_pair_gate13 import KnownL2Audit, LIGHT_POLICY, SamplingAudit


def trainer_source():
    code = parent.trainer_source()
    replacements = (
        ('                evaluate(0)\n',
         '                evaluate(0)\n                acquisition.verify_initial_maps(data)\n'),        ("'known original Bell v3 environment'", "'Gate 15 fixed analytic environment schedule'"),
        ('from infrastructure.bell_material_pair_gate13 import KnownBellV3Audit as KnownL2Audit\n'
         '        known_audit = KnownL2Audit()', 'known_audit = acquisition.light_audit'),
        ("tensor(pool['linear_components'][selected,2])", 'tensor(acquisition.target(step, selected, pool))'),
        ('                                o=shade(pp,vv,nn,step,True)',
         '                                with acquisition.light(shader,acquisition.training_light(step)):\n'
         '                                    o=shade(pp,vv,nn,step,True)'),
        ("row=dict(completed_updates=step+1,lr=lr", "row=dict(completed_updates=step+1,illumination=acquisition.training_light(step),lr=lr"),
        ("acquisition.save_npz(args.output/'native-reference-gate.npz',",
         "acquisition.save_npz(args.output/f'native-reference-{acquisition.active_light}.npz',"),
        ("report['native_reference_gate']=gate", "report.setdefault('native_reference_gates',{})[acquisition.active_light]=gate"),
        ("'original Bell v3, accepted Gate 12 geometry-specific reference'", "'each training light, independent FP64 reference'"),
    )
    for old, new in replacements:
        m.require(code.count(old)==1, f'Unexpected Gate 15 K1 adapter site: {old}')
        code = code.replace(old,new,1)
    start = '        # No training gradient or state update enters this independent parity gate.'
    end = "        if heterogeneous:\n            pool=hetero.fit_pool(data)"
    m.require(code.count(start)==code.count(end)==1 and code.index(start)<code.index(end),
              'Missing original K1 compatibility gate')
    a,b = code.index(start),code.index(end)
    # Every gate uses the original no-grad, fixed-seed scoped native test.
    original = ''.join('        '+line if line.strip() else line for line in code[a:b].splitlines(keepends=True))
    return (code[:a]+'        for light in acquisition.gate_lights:\n'
            '            with acquisition.light(shader,light):\n'+original+code[b:])


class ActiveLightPolicy(dict):
    def __init__(self, acquisition):
        super().__init__(LIGHT_POLICY)
        self.acquisition = acquisition

    def __getitem__(self, key):
        if key=='environment':
            return m.LIGHTS[self.acquisition.active_light]
        return super().__getitem__(key)


class Acquisition(parent.Acquisition):
    def __init__(self, f, p, args):
        super().__init__(f,p,args)
        self.active_light = 'L0'
        self.gate_lights = ('L1',) if args.phase=='L1' else ('L0','L1')
        self.light_audit = KnownL2Audit()
        original = KnownL2Audit.attached.__wrapped__
        guarded = FunctionType(original.__code__,dict(original.__globals__,LIGHT_POLICY=ActiveLightPolicy(self)))
        self.light_audit.attached = lambda shader: contextmanager(guarded)(self.light_audit,shader)

    @contextmanager
    def light(self, shader, name):
        m.require(self.active_light=='L0' and shader.cfg['known_environment']==m.LIGHTS['L0'],
                  'Unexpected nested light scope or original light drift')
        self.active_light = name
        shader.cfg['known_environment'] = m.LIGHTS[name]
        try:
            yield
        finally:
            shader.cfg['known_environment'] = m.LIGHTS['L0']
            self.active_light = 'L0'

    def runtime(self, args):
        f,p = self.f,self.p
        m.require(m.read(args.authorization)==m.authorization(f,args.commit,args.freeze_sha256)
                  and m.digest(args.authorization)==args.authorization_sha256
                  and args.initial_sha256==f['base_initial']['sha256']
                  and m.digest(args.initial)==args.initial_sha256
                  and args.output==Path('/outputs')/args.phase and not args.output.exists(),
                  'Exact fresh Gate 15 approval and initialization required')
        from experiments.bell_illumination_reference_gate15 import validate_runtime, verified_phase
        validate_runtime((args.authorization,*p.values()))
        m.verified_control(f,p)
        self.reference = verified_phase(f,args,'references',Path('/reference_gate15'))
        return dict(f,arm_training=dict(f['arms'][args.phase],initial_sha256=args.initial_sha256,
                    benchmark_generation_sha256=m.parent.GENERATION)),m.read(args.authorization)

    def dataset(self, f, root, admission, verification):
        generation,data = super().dataset(f,root,admission,verification)
        if self.record is None:
            m.require(m.parent.support_identity(data)==f['support'], 'Original broad-light observation identity differs')
        return generation,data

    def initial_identity(self, *args):
        result = super().initial_identity(*args)
        m.require(result==m.read(self.p['L0']/'initial.json'),
                  'Full broad-light-built initial state differs from archived K1-Oracle')
        return result

    def verify_initial_maps(self, data):
        control = m.read(self.p['L0']/'recovery.json')
        for camera,view in data.items():
            name = f'step-00000/camera-{camera}/materials.npz'
            m.check(self.p['L0']/name,control['outputs'][name])
            a,b = numeric(self.p['L0']/name),numeric(self.args.output/name)
            np.testing.assert_array_equal(np.flatnonzero(b['hit_mask']),view['pixel_indices'])
            for key in ('hit_mask','mx','my','kd','metallic','rotation','Q_world','linear_rgb'):
                np.testing.assert_array_equal(a[key],b[key],err_msg=f'Initial {key} differs at camera {camera}')
        self.storage.json(self.args.output/'initial-physical-parity.json',
                          {'status':'pass','illumination':'L0','cameras':len(data)})

    def fit_pool(self, data):
        m.require(self.record is None, 'One fitting pool required')
        pool = m.parent.fit_pool(data)
        m.require(set(pool)==set(m.parent.FIT_KEYS),'Forbidden optimizer inputs')
        from experiments.train_bell_dense_known_l2_v1 import RecordedPositions
        from experiments.bell_illumination_reference_gate15 import reference_view
        # The target pool has only measured RGB. Labels used for reference generation never enter the loop.
        self.rotated_targets = np.concatenate([
            reference_view(self.reference,data[c],c)['components'][1,:,0,2] for c in self.SPLITS['fitting']])
        self.record = RecordedPositions(pool['position'],self.args.output)
        self.sampling = SamplingAudit(self.args.output,self.p['L0']/'sampling-tapes.jsonl')
        self.storage.file(self.record.path)
        self.storage.file(self.sampling.path)
        return dict(pool,position=self.record)

    def training_light(self, step):
        return m.schedule(self.args.phase,step)

    def target(self, step, selected, pool):
        return self.rotated_targets[selected] if self.training_light(step)=='L1' else pool['linear_components'][selected,2]

    def compatibility_rgb(self, camera, indices):
        if self.active_light=='L0':
            return super().compatibility_rgb(camera,indices)
        from experiments.bell_illumination_reference_gate15 import reference_view
        v = reference_view(self.reference,dict(pixel_indices=self.data_pixels(camera)),camera)
        return v['components'][:,indices,0,2]

    def route_plan(self, work, paired):
        count = 32*len(self.gate_lights)
        return dict(super().route_plan(work,paired),compatibility=count,
                    evaluation=work['shader_calls']-10000-count)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=m.ARMS)
    for flag in ('commit','freeze-sha256','authorization-sha256'):
        cli.add_argument('--'+flag,required=True)
    a = cli.parse_args()
    a.freeze = m.ROOT/m.FREEZE
    f = m.freeze(a.freeze_sha256)
    p = m.paths(f,native=True)
    a.output = Path('/outputs')/a.phase
    a.authorization = Path('/authorization.json')
    a.image_id = f['image']
    a.initial = a.arm_initial = p['initial']
    a.oracle = a.benchmark = p['oracle']
    a.admission,a.verification = p['admission'],p['verification']
    a.initial_sha256,a.benchmark_sha256 = f['base_initial']['sha256'],m.parent.GENERATION
    code = trainer_source()
    m.require(sha256(code.encode()).hexdigest()==f['arms'][a.phase]['trainer_sha256'],
              'Trainer overlay identity differs')
    namespace = dict(__name__='bell_gate15_native',__file__=str(m.ROOT/'experiments/donut_material_recovery_v1.py'))
    exec(compile(code,'bell-illumination-gate15','exec'),namespace)
    namespace.update(SHADER=m.parent.SHADER,POLICY=m.parent.POLICY)
    namespace['train'](a,acquisition=Acquisition(f,p,a))


if __name__=='__main__':
    from experiments.donut_reconstructed_geometry_v1 import interrupted
    signal.signal(signal.SIGTERM,interrupted)
    main()
