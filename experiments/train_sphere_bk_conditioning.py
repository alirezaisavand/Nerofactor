"""Add exactly one spectral term to the accepted fixed-HDR B-K optimization loop."""
from contextlib import contextmanager
from types import FunctionType, SimpleNamespace
from hashlib import sha256

from experiments import train_sphere_stage2_identifiability as base
from experiments.bell_tensor_gate16_v2 import replace
from scientific_variants import sphere_spectral_conditioning as spectral
from infrastructure.signatures import require

ARM = 'B-P'


EDITS = (
    ('shader_class=weak_start_shader(shader_class)',
     'shader_class=acquisition.wrap(weak_start_shader(shader_class))'),
    ('                        loss=training_objective(photo,reg,white,include_diffuse_white=include_diffuse_white)',
     '                        penalty,spectral_witness=acquisition.penalty()\n'
     '                        loss=training_objective(photo,reg,white,include_diffuse_white=include_diffuse_white)+penalty'),
    ("                        if ablation or spatial:\n                            row['optimization_loss']",
     "                        row.update(spectral_witness)\n"
     "                        if ablation or spatial:\n                            row['optimization_loss']"),
    ('                            terms=dict(photo=photo,material=reg,energy=energy,specular=spec)',
     '                            terms=dict(photo=photo,material=reg,energy=energy,specular=spec,spectral=penalty)'),
    ("        report.setdefault('optimization_terms',['RGB_loss','material_prior','diffuse_white_prior'])",
     "        report['optimization_terms']=['RGB_loss','material_prior','diffuse_white_prior','upper_major_penalty']"),
)


def compile_source(fixed,replay=False):
    require(fixed and not replay,'The spectral variant is a fresh fixed-light history')
    source=replace(base.compile_source(True),EDITS)
    restored=replace(source,tuple((b,a) for a,b in EDITS))
    require(restored==base.compile_source(True),'Unexpected inherited trainer difference')
    compile(source,'sphere-bk-spectral-native','exec')
    return source


def fingerprint():
    return sha256(compile_source(True).encode()).hexdigest()


class Acquisition(base.Acquisition):
    observe_upper=False
    upper=None

    def wrap(self,cls):
        return spectral.observe_shader(cls,self)

    def record_upper(self,value):
        require(self.upper is None,'Duplicate pre-bound tensor capture')
        self.upper=value

    @contextmanager
    def sampling_step(self,step,torch):
        with super().sampling_step(step,torch):
            self.observe_upper=True
            try:
                yield
            finally:
                self.observe_upper=False

    def penalty(self):
        import torch

        z=self.upper
        self.upper=None
        require(z is not None and z.shape==(512,) and bool(torch.isfinite(z).all()),
                'Missing finite pre-bound spectrum for the training batch')
        loss=spectral.cost(torch,z)
        detached=z.detach()
        stats=dict(upper_major_penalty=float(loss.detach()),upper_major_mean=float(detached.mean()),
                   upper_major_max=float(detached.max()),upper_major_active=int((detached>spectral.KNEE).sum()))
        return loss,stats


def execute(f,args,paths,freeze_check):
    # Only the receiving-arm dispatch is aliased. Fixed HDR, initialization and
    # all native guards execute through the accepted V3 entry point.
    plan=SimpleNamespace(ARMS={**base.plan.ARMS,ARM:('beckmann','fixed')})
    launch=FunctionType(base.execute.__code__,dict(base.execute.__globals__,plan=plan,
                       compile_source=compile_source,Acquisition=Acquisition))
    launch(f,args,paths,freeze_check,replay=False)
