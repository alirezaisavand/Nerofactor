"""Upgrade the independent map audit while keeping the native renderer in FP32."""
from pathlib import Path
import inspect
import sys
from types import FunctionType

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_tensor_gate16_v2 as m
from benchmarks.bell_known_l2_v1 import validate_map
from benchmarks.donut_recovery_v1 import numeric
from experiments import analyze_bell_tensor_gate16 as analysis
from experiments import bell_tensor_held_gate16 as held
from experiments import train_bell_tensor_gate16 as native

PRECISIONS = dict(stored_directions='float64', direction_input='float32',
                  native_RGB='float32', reference_RGB='float64', renormalized=False)


def reference_map(directions, light):
    """Evaluate analytic radiance at the rounded directions sent to the shader."""
    m.require(directions.dtype==np.float64 and directions.ndim==3 and directions.shape[-1]==3
              and np.isfinite(directions).all(), 'Invalid stored illumination directions')
    inputs=directions.astype(np.float32).astype(np.float64)
    value=np.broadcast_to(np.asarray(light['ambient'],np.float64),inputs.shape).copy()
    for lobe in light['lobes']:
        products=inputs*np.asarray(lobe['axis'],np.float64)
        power=lobe['power']
        m.require(type(power) is int and power>0,'Expected a positive integer light power')
        base=np.maximum((products[...,0]+products[...,1])+products[...,2],0)
        # Fixed operations keep the saved FP64 array reproducible across CPU runtimes.
        lobe_value=np.ones_like(base)
        while power:
            if power & 1:
                lobe_value=lobe_value*base
            power >>= 1
            if power:
                base=base*base
        value+=lobe_value[...,None]*np.asarray(lobe['RGB'],np.float64)
    return value


def audit_map(directions, native_rgb, reference_rgb, light):
    m.require(native_rgb.dtype==np.float32 and reference_rgb.dtype==np.float64
              and native_rgb.shape==reference_rgb.shape==directions.shape,'Illumination precision or shape differs')
    np.testing.assert_array_equal(reference_rgb,reference_map(directions,light))
    return dict(validate_map(native_rgb,reference_rgb),precisions=PRECISIONS)


def verify_illumination(root, receipt):
    for entry in receipt['saved_endpoints']:
        directory=root/f"step-{entry['step']:05d}"
        z=numeric(directory/'illumination.npz')
        saved=m.read(directory/'metrics.json')['illumination']
        m.require(saved==entry['metrics']['illumination'],'Saved and receipted illumination metrics differ')
        replay=audit_map(z['directions'],z['linear_RGB'],z['known_linear_RGB'],m.ACTIVE_SHADER['known_environment'])
        actual=saved['analytic_agreement']
        m.require(actual.keys()==replay.keys() and actual['precisions']==replay['precisions'],
                  'Illumination audit precision witness differs')
        for key in ('maximum_absolute','relative_L2'):
            np.testing.assert_allclose(actual[key],replay[key],rtol=2e-12,atol=1e-15)
        # The display metric uses sin(theta) area weights on the fixed map grid.
        rows,cols,_=z['directions'].shape
        y,_=np.mgrid[:rows,:cols]
        weight=np.sin((y+.5)/rows*np.pi)[...,None]
        q=z['known_linear_RGB']
        weighted=float(np.sqrt((((z['linear_RGB']-q)**2)*weight).sum()/max(((q**2)*weight).sum(),1e-15)))
        np.testing.assert_allclose(saved['relative_L2'],weighted,rtol=2e-12,atol=1e-15)


def replace(code, edits):
    for old,new in edits:
        m.require(code.count(old)==1,f'Expected one Gate 16 v2 adapter site: {old}')
        code=code.replace(old,new,1)
    return code


def trainer_source():
    return replace(native.trainer_source(),(
        ("                from benchmarks.bell_reference_e11 import environment\n"
         "                ENVIRONMENT=acquisition.illumination\n"
         "                truth_light=environment(tensor(directions),ENVIRONMENT).cpu().numpy()",
         "                truth_light=acquisition.illumination_reference(directions)"),
        ("acquisition.validate_map(light,truth_light)", "acquisition.audit_illumination(directions,light,truth_light)"),
    ))


class Acquisition(native.Acquisition):
    freeze=staticmethod(m.freeze)

    def illumination_reference(self,directions):
        return reference_map(directions,self.illumination)

    def audit_illumination(self,directions,value,reference):
        return audit_map(directions,value,reference,self.illumination)


def bind(function, **bindings):
    return FunctionType(function.__code__,dict(function.__globals__,m=m,**bindings))


def overlay(function, edits, **bindings):
    code=replace(inspect.getsource(function),edits)
    namespace=dict(function.__globals__,m=m,**bindings)
    exec(compile(code,f'gate16-v2-{function.__name__}','exec'),namespace)
    return namespace[function.__name__]


VERIFICATION_EDITS = (
    ("    for step in m.STEPS:\n"
     "        z=numeric(root/f'step-{step:05d}/illumination.npz')\n"
     "        validate_map(z['linear_RGB'],z['known_linear_RGB'])",
     "    verify_illumination(root,r)"),
)


def verify_training():
    return overlay(analysis.verify_training,VERIFICATION_EDITS,verify_illumination=verify_illumination)


def main():
    training=verify_training()
    comparison=bind(analysis.compare_training,verify_training=training)
    entry=overlay(analysis.main,(
        ("from experiments.bell_tensor_held_gate16 import execute","execute=run_held"),
        ("from experiments.train_bell_tensor_gate16 import train as execute","execute=run_training"),
        ("from experiments.bell_tensor_held_gate16 import verify","verify=verify_held"),
    ),run_training=bind(native.train,trainer_source=trainer_source,Acquisition=Acquisition),
       run_held=bind(held.execute),verify_held=bind(held.verify),
       verify_training=training,compare_training=comparison,analyze=bind(analysis.analyze,compare_training=comparison))
    entry()


if __name__=='__main__':
    import signal
    from experiments.donut_reconstructed_geometry_v1 import interrupted
    signal.signal(signal.SIGTERM,interrupted)
    main()
