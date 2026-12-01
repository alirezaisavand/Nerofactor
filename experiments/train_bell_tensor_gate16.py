"""Accepted Final tensor loop with Gate 13 acquisition and storage accounting."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import FunctionType, SimpleNamespace
import json

import numpy as np

from benchmarks import bell_tensor_gate16 as m
from experiments import train_bell_material_geometry_gate13 as v1
from experiments import train_bell_material_geometry_gate13_v3 as storage
from experiments import train_donut_matched_geometry_v1 as gate4
from experiments.bell_final_tensor_admission_v1 import tensor_admission
from experiments.bell_illumination_reference_gate15 import validate_runtime
from infrastructure.bell_material_pair_gate13 import KnownL2Audit, LIGHT_POLICY, SamplingAudit


def trainer_source():
    adapt=FunctionType(v1.trainer_source.__code__,dict(v1.trainer_source.__globals__,
                       inherited_source=lambda _:gate4.trainer_source(True)))
    account=FunctionType(storage.trainer_source.__code__,dict(storage.trainer_source.__globals__,
                         parent=SimpleNamespace(trainer_source=adapt)))
    code=account()
    edits=(
        ('        known_audit = KnownL2Audit()', '        known_audit = acquisition.light_audit'),
        ("'known original Bell v3 environment'","'known rotated L2'"),
        ("'original Bell v3, accepted Gate 12 geometry-specific reference'","'rotated L2, archived Gate 15 FP64 reference'"),
        ('effective_shader=deepcopy(SHADER)','effective_shader=deepcopy(acquisition.active_shader)'),
        ('        if known_audit:\n            light_handles.enter_context(known_audit.attached(shader))',
         '        acquisition.activate_lights(shader,sibling)\n        if known_audit:\n            light_handles.enter_context(known_audit.attached(shader))'),
        ("np.savez_compressed(args.output/'paired-initial-gate.npz',**capture)",
         "acquisition.save_npz(args.output/'paired-initial-gate.npz',**capture)"),
    )
    for a,b in edits:
        m.require(code.count(a)==1,f'Missing exact Gate 16 trainer site: {a}')
        code=code.replace(a,b,1)
    return code


class TensorSamplingAudit(SamplingAudit):
    """Retain ordinary RNG observation and witness the extra seed-specific Gaussian tape."""
    def __init__(self,output,offset):
        super().__init__(output)
        self.offset=offset
        self.gaussian=output/'gaussian-tapes.jsonl'
        self.gaussian_stream=self.gaussian.open('x')

    @contextmanager
    def step(self,step,torch):
        randn=torch.randn
        witness=[]
        def draw(*shape,**kw):
            value=randn(*shape,**kw)
            generator=kw.get('generator')
            m.require(generator is not None and generator.initial_seed()==self.offset+step
                      and tuple(value.shape)==(512,1024,3) and str(value.device)=='cuda:0'
                      and value.dtype==torch.float32,'Unexpected tensor Gaussian tape')
            row=dict(step=step,seed=generator.initial_seed(),shape=list(value.shape))
            if step in self.PROBES:
                row['values_sha256']=sha256(value.detach().cpu().numpy().tobytes()).hexdigest()
            witness.append(row)
            return value
        torch.randn=draw
        try:
            with super().step(step,torch):
                yield
        finally:
            torch.randn=randn
        m.require(len(witness)==1,'Expected one explicit Gaussian tape per tensor step')
        self.gaussian_stream.write(json.dumps(witness[0],sort_keys=True)+'\n')
        self.gaussian_stream.flush()

    def close(self):
        super().close()
        self.gaussian_stream.close()


class Acquisition(storage.Acquisition):
    freeze=staticmethod(m.freeze)
    illumination=m.g15.LIGHTS['L1']
    active_shader=m.ACTIVE_SHADER

    def runtime(self,args):
        f,p=self.f,self.p
        validate_runtime((args.authorization,*p.values()))
        m.require(args.phase in m.ARMS and args.output==Path('/outputs')/args.phase
                  and not args.output.exists(),'Fresh Gate 16 output required')
        self.reference,*_=m.archives(f,p)
        audit=KnownL2Audit.attached.__wrapped__
        guarded=FunctionType(audit.__code__,dict(audit.__globals__,
                                 LIGHT_POLICY=dict(LIGHT_POLICY,environment=self.illumination)))
        self.light_audit=KnownL2Audit()
        self.light_audit.attached=lambda shader:contextmanager(guarded)(self.light_audit,shader)
        recipe=f['arms'][args.phase]
        active=dict(recipe,initial_sha256=args.initial_sha256,benchmark_generation_sha256=m.g15.parent.GENERATION)
        return dict(f,arm_training=active,tensor_training=dict(active,arms=list(m.pair.d9.ARMS),
                       initialization_policy=m.pair.INITIALIZATION,surface_q_enabled=False)),m.read(args.authorization)

    def activate_lights(self,shader,sibling):
        for model in (shader,sibling):
            m.require(model.cfg['known_environment']==m.SHADER['known_environment'],
                      'Historical construction light identity differs')
            model.cfg['known_environment']=self.illumination

    def dataset(self,f,root,admission,verification):
        generation,data=super().dataset(f,root,admission,verification)
        if self.record is None:
            m.require(m.g15.parent.support_identity(data)==f['support'],'Gate 15 support changed')
        return generation,m.directional_data(data,self.reference)

    def compatibility_rgb(self,camera,indices):
        from experiments.bell_illumination_reference_gate15 import reference_view
        v=reference_view(self.reference,dict(pixel_indices=self.data_pixels(camera)),camera)
        return v['components'][:,indices,0,2]

    def fit_pool(self,data):
        from experiments.train_bell_dense_known_l2_v1 import RecordedPositions
        m.require(self.record is None,'One frozen fitting pool allowed')
        pool=m.g15.parent.fit_pool(data)
        m.require(set(pool)==set(m.g15.parent.FIT_KEYS),'Optimizer inventory changed')
        self.record=RecordedPositions(pool['position'],self.args.output)
        self.sampling=TensorSamplingAudit(self.args.output,m.pair.d9.REPRESENTATION['training_tape_seed_offset'])
        for name in (self.record.path,self.sampling.path,self.sampling.gaussian):
            self.storage.file(name)
        return dict(pool,position=self.record)

    @contextmanager
    def sampling_step(self,step,torch):
        with super().sampling_step(step,torch):
            yield
        self.storage.file(self.sampling.gaussian)

    def tensor_admission(self,*args):
        result=tensor_admission(*args)
        self.storage.file(self.args.output/'tensor-physical-admission.npz')
        return result


def train(f,args,p):
    args.output=Path('/outputs')/args.phase
    args.image_id=f['image']
    args.initial,args.arm_initial=p['initial'],p[args.phase]
    args.oracle=args.benchmark=p['oracle']
    args.admission,args.verification=p['admission'],p['verification']
    args.initial_sha256,args.benchmark_sha256=f['base_initial']['sha256'],m.g15.parent.GENERATION
    code=trainer_source()
    m.require(sha256(code.encode()).hexdigest()==f['arms'][args.phase]['trainer_sha256'],'Gate 16 trainer identity differs')
    namespace=dict(__name__='bell_gate16_native',__file__=str(m.ROOT/'experiments/donut_material_recovery_v1.py'))
    exec(compile(code,'bell-tensor-gate16','exec'),namespace)
    namespace.update(SHADER=m.SHADER,POLICY=m.g15.parent.POLICY)
    namespace['train'](args,acquisition=Acquisition(f,p,args))
