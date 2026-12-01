"""Exercise both audit dispatches against the preserved failed map."""
import ast
from copy import deepcopy
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import bell_tensor_gate16_v2 as m
from benchmarks.bell_e11 import ENV
from benchmarks.donut_recovery_v1 import numeric
from experiments import bell_tensor_gate16_v2 as audit
from infrastructure.signatures import SignatureError


@pytest.fixture(scope='module')
def recorded_map():
    proof=m.read(m.ROOT/m.FAILURE)
    prior=m.original.freeze(m.ROOT/m.original.FREEZE,m.V1_SHA)
    path=Path(prior['host_output'])/'Final-Chart/step-00000/illumination.npz'
    diagnosis=m.read((m.ROOT/m.FAILURE).with_name('illumination-diagnosis.json'))
    m.check(path,diagnosis['illumination_map'])
    assert proof['status']=='failed_before_optimization'
    return numeric(path),prior


def test_saved_fp32_failure_and_independent_fp64_wrong_light_controls(recorded_map):
    z,prior=recorded_map
    d,n=z['directions'],z['linear_RGB']
    with pytest.raises(SignatureError,match='illumination map differs'):
        audit.validate_map(n,z['known_linear_RGB'])
    for name,light in [('L1',prior['lights']['L1']),('construction',prior['construction_shader']['known_environment']),
                       ('broad',ENV),('third',prior['lights']['third'])]:
        expected=audit.reference_map(d,light)
        if name=='L1':
            report=audit.audit_map(d,n,expected,light)
            assert report['precisions']==audit.PRECISIONS
            np.testing.assert_allclose(report['relative_L2'],1.664557366e-6,rtol=1e-8)
        else:
            with pytest.raises(SignatureError,match='illumination map differs'):
                audit.audit_map(d,n,expected,light)


def audit_nodes():
    tree=ast.parse(audit.trainer_source())
    evaluate=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='evaluate')
    block=next(n for n in ast.walk(evaluate) if isinstance(n,ast.With) and
               any(isinstance(s,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='truth_light'
                   for t in s.targets) for s in n.body))
    start=next(i for i,n in enumerate(block.body) if isinstance(n,ast.Assign)
               and any(isinstance(t,ast.Name) and t.id=='truth_light' for t in n.targets))
    native=compile(ast.Module(body=block.body[start:],type_ignores=[]),'generated-map-audit','exec')
    tree=ast.parse(audit.replace(inspect.getsource(audit.analysis.verify_training),audit.VERIFICATION_EDITS))
    verify=next(s for s in tree.body[0].body if isinstance(s,ast.Expr) and isinstance(s.value,ast.Call)
                and isinstance(s.value.func,ast.Name) and s.value.func.id=='verify_illumination')
    offline=compile(ast.Module(body=[verify],type_ignores=[]),'generated-offline-audit','exec')
    return native,offline


def test_generated_native_and_file_only_audit_boundaries(recorded_map,tmp_path):
    z,_=recorded_map
    native,offline=audit_nodes()
    dst=tmp_path/'step-00000'
    dst.mkdir()
    acq=object.__new__(audit.Acquisition)
    acq.save_npz=lambda path,**arrays: np.savez_compressed(path,**arrays)
    y,_=np.mgrid[:128,:256]
    metrics={}
    registered=[]
    exec(native,dict(np=np,acquisition=acq,destination=dst,directions=z['directions'],light=z['linear_RGB'],
                    theta=(y+.5)/128*np.pi,metrics=metrics,known_audit=True,calibration=None,
                    report={'effective_lighting':'known rotated L2'},illumination_preview=lambda *args:{},
                    storage=SimpleNamespace(json=m.write,file=registered.append)))
    assert registered==[dst/'illumination-preview.png']
    receipt=dict(saved_endpoints=[dict(step=0,metrics=deepcopy(metrics))])

    def verify():
        exec(offline,dict(root=tmp_path,r=receipt,verify_illumination=audit.verify_illumination))

    verify()
    arrays=numeric(dst/'illumination.npz')
    np.testing.assert_array_equal(arrays['linear_RGB'],z['linear_RGB'])
    assert arrays['known_linear_RGB'].dtype==np.float64
    modified=arrays['known_linear_RGB'].copy()
    modified.flat[0]=np.nextafter(modified.flat[0],np.inf)
    np.savez_compressed(dst/'illumination.npz',**dict(arrays,known_linear_RGB=modified))
    with pytest.raises(AssertionError):
        verify()
    np.savez_compressed(dst/'illumination.npz',**arrays)
    metrics['illumination']['analytic_agreement']['relative_L2']*=1.01
    (dst/'metrics.json').unlink()
    m.write(dst/'metrics.json',metrics)
    receipt['saved_endpoints'][0]['metrics']=metrics
    with pytest.raises(AssertionError):
        verify()


def test_generated_finalization_binds_only_v2():
    tree=ast.parse(audit.trainer_source())
    block=next(n for n in ast.walk(tree) if isinstance(n,ast.If)
               and isinstance(n.test,ast.Name) and n.test.id=='heterogeneous'
               and any(isinstance(v,ast.Attribute) and v.attr=='freeze' for b in n.body for v in ast.walk(b)))
    code=compile(ast.Module(body=[block],type_ignores=[]),'gate16-v2-finalization','exec')
    acq=object.__new__(audit.Acquisition)
    calls=[]
    acq.dataset=lambda *args:calls.append(args)
    path=m.ROOT/m.FREEZE
    work=m.read(path)['arms']['Final-Chart']['work']

    def run(path,sha):
        args=SimpleNamespace(freeze=path,freeze_sha256=sha,benchmark='oracle',admission='a',verification='v')
        exec(code,dict(heterogeneous=True,hetero=acq,freeze='v2',args=args,require=m.require,
                       report={'counters':work},bound={'work':work}))

    run(path,m.digest(path))
    assert calls==[('v2','oracle','a','v')]
    with pytest.raises(SignatureError,match='Foreign Gate 16 v2'):
        run(m.ROOT/m.original.FREEZE,m.V1_SHA)
    assert len(calls)==1
