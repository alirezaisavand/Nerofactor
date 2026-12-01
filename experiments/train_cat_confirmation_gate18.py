"""Acquisition-only attachment of the accepted Final and K1 trainer bodies."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import FunctionType

import numpy as np

from benchmarks import cat_confirmation_gate18 as m
from benchmarks.bell_known_l2_v1 import LIGHT_POLICY
from benchmarks.donut_heterogeneous_training_v1 import TARGET_KEYS, FIT_KEYS, point_errors
from experiments import bell_tensor_gate16_v2 as g16
from experiments import train_bell_material_geometry_gate13_v3 as inherited
from experiments.train_bell_dense_known_l2_v1 import RecordedPositions
from infrastructure.bell_material_pair_gate13 import KnownL2Audit, SamplingAudit


def trainer_source(arm):
    if arm in m.TENSOR:
        code=g16.trainer_source()
    else:
        code=g16.replace(inherited.trainer_source(),(
            ('from infrastructure.bell_material_pair_gate13 import KnownBellV3Audit as KnownL2Audit\n'
             '        known_audit = KnownL2Audit()', 'known_audit = acquisition.light_audit'),
            ("'known original Bell v3 environment'","'known rotated L2'"),
            ("effective_shader=deepcopy(SHADER)","effective_shader=deepcopy(acquisition.active_shader)"),
            ('        if known_audit:\n            light_handles.enter_context(known_audit.attached(shader))',
             '        acquisition.activate_lights(shader,sibling)\n        if known_audit:\n'
             '            light_handles.enter_context(known_audit.attached(shader))'),
            ("'original Bell v3, accepted Gate 12 geometry-specific reference'", "'known directional L1, independent Cat reference'"),
            ('                from benchmarks.bell_reference_e11 import environment\n'
             '                ENVIRONMENT=acquisition.illumination\n'
             '                truth_light=environment(tensor(directions),ENVIRONMENT).cpu().numpy()',
             '                truth_light=acquisition.illumination_reference(directions)'),
            ('acquisition.validate_map(light,truth_light)','acquisition.audit_illumination(directions,light,truth_light)'),
        ))
    return g16.replace(code,(
        ("auth.get('researcher_admitted_dataset') is True", "auth.get('preapproved_numeric_admission_passed') is True"),
        ("'Separate explicit dataset admission/training approval required'", "'Explicit conditional Cat approval and verified reference required'"),
        ("O1_handoff_sha256=auth['O1_handoff_sha256'],oracle_assisted_correspondence=True,heterogeneous_dataset=False",
         "reference_verification_sha256=auth['reference_verification_sha256'],synthetic_oracle=True,heterogeneous_dataset=False"),
    ))


class Acquisition(g16.Acquisition):
    PANEL,SPLITS=m.PANEL,m.SPLITS
    TARGET_KEYS=TARGET_KEYS
    ADMISSION=m.PROTOCOL+'-conditional-reference'
    point_errors=staticmethod(point_errors)
    freeze=staticmethod(m.freeze)
    illumination=m.LIGHTS['L1']

    def runtime(self,args):
        from experiments.bell_illumination_reference_gate15 import validate_runtime
        from experiments.analyze_cat_confirmation_gate18 import admitted_reference

        f,p=self.f,self.p
        validate_runtime((args.authorization,args.benchmark,args.verification,*p.values()))
        auth=m.read(args.authorization)
        m.require(args.phase in m.ARMS and args.output==Path('/outputs')/args.phase and not args.output.exists(),
                  'Fresh Cat arm required')
        m.require(m.digest(args.authorization)==args.authorization_sha256
                  and auth==m.authorization(f,args.commit,args.freeze_sha256),'Conditional Cat approval differs')
        verification=admitted_reference(f,args,args.benchmark,args.verification)
        m.require(verification['reference_receipt']['sha256']==args.benchmark_sha256,'Cat reference binding differs')
        self.support=verification['support']
        audit=KnownL2Audit.attached.__wrapped__
        guarded=FunctionType(audit.__code__,dict(audit.__globals__,LIGHT_POLICY=dict(LIGHT_POLICY,environment=self.illumination)))
        self.light_audit=KnownL2Audit()
        self.light_audit.attached=lambda shader:contextmanager(guarded)(self.light_audit,shader)
        recipe=f['arms'][args.phase]
        work=m.support_work(self.support['view_counts'],args.phase)
        m.require(all(val<=recipe['work_ceiling'][key] for key,val in work.items()),'Cat native work exceeds freeze cap')
        active=dict(recipe,work=work,limits=dict(recipe['limits'],**work,inner_seconds=f['resources']['inner_seconds'],
                    output_bytes=f['resources']['output_bytes_per_arm']),initial_sha256=args.initial_sha256,
                    benchmark_generation_sha256=args.benchmark_sha256)
        setup=dict(f,support=self.support,arm_training=active)
        if args.phase in m.TENSOR:
            setup['tensor_training']=dict(active,arms=list(m.g16.pair.d9.ARMS),
                initialization_policy=f['initialization'],surface_q_enabled=False)
        return setup,dict(auth,preapproved_numeric_admission_passed=True,
                          benchmark_generation_sha256=args.benchmark_sha256,
                          reference_verification_sha256=args.reference_verification_sha256)

    def activate_lights(self,shader,sibling):
        for model in (shader,sibling) if sibling is not None else (shader,):
            m.require(model.cfg['known_environment']==self.f['construction_shader']['known_environment'],
                      'Cat construction light differs')
            model.cfg['known_environment']=self.illumination

    def geometry(self,f,path):
        m.require(path==self.p['mesh'],'Cat source mesh binding differs')
        v,faces=m.geometry(f,path)
        return dict(vertices_native=v,triangles=faces),None,{'source_mesh':m.item(path),'oracle_derivation':f['inventory']}

    def dataset(self,f,root,admission,verification):
        from experiments.analyze_cat_confirmation_gate18 import admitted_reference

        m.require((root,admission,verification)==(self.args.benchmark,self.args.verification,self.args.verification),
                  'Cat reference paths differ')
        admitted_reference(f,self.args,root,verification)
        if self.record is not None:
            self.record.verify(self.support['photometric_index_sha256'])
        self.views=m.dataset(root)
        return m.read(root/'receipt.json'),self.views

    def fit_pool(self,data):
        m.require(self.record is None,'Only one Cat fitting pool permitted')
        pool={k:np.concatenate([data[c][k] for c in self.SPLITS['fitting']]) for k in FIT_KEYS}
        self.record=RecordedPositions(pool['position'],self.args.output)
        if self.args.phase in m.TENSOR:
            self.sampling=g16.native.TensorSamplingAudit(self.args.output,m.g16.pair.d9.REPRESENTATION['training_tape_seed_offset'])
            self.storage.file(self.sampling.gaussian)
        else:
            self.sampling=SamplingAudit(self.args.output)
        for path in (self.record.path,self.sampling.path):
            self.storage.file(path)
        return dict(pool,position=self.record)

    @contextmanager
    def sampling_step(self,step,torch):
        with inherited.Acquisition.sampling_step(self,step,torch):
            yield
        if self.args.phase in m.TENSOR:
            self.storage.file(self.sampling.gaussian)

    def compatibility_rgb(self,camera,indices):
        view=self.views[camera]
        return np.stack([view[k][indices,2] for k in ('coarse_components','linear_components')])


def train(f,args,p):
    args.output=Path('/outputs')/args.phase
    args.image_id=f['image']
    args.initial,args.arm_initial=p['initial'],p[args.phase]
    args.oracle=p['mesh']
    args.benchmark=Path('/reference')
    args.admission=args.verification=Path('/reference-verification.json')
    args.initial_sha256=f['base_initial']['sha256']
    args.benchmark_sha256=m.digest(args.benchmark/'receipt.json')
    source=trainer_source(args.phase)
    m.require(sha256(source.encode()).hexdigest()==f['arms'][args.phase]['trainer_sha256'],'Cat trainer identity differs')
    namespace=dict(__name__='cat_gate18_native',__file__=str(m.ROOT/'experiments/donut_material_recovery_v1.py'))
    exec(compile(source,'cat-gate18-native','exec'),namespace)
    namespace.update(SHADER=f['construction_shader'],POLICY=f['policy'])
    namespace['train'](args,acquisition=Acquisition(f,p,args))
