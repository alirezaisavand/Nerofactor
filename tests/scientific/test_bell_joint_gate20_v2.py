"""CPU coverage of the failed generated D2 site and mixed endpoint provenance."""
import ast
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import bell_joint_gate20_v2 as m
from experiments import bell_joint_gate20_v2 as run
from experiments.bell_neural_material_e16 import state_hash
from infrastructure.bell_material_initial_gate13_v2 import KEY, contract, signature
from infrastructure.bell_material_storage_gate13 import OutputBytes
from infrastructure.signatures import SignatureError


@pytest.fixture(scope='module')
def plan():
    path=m.ROOT/m.FREEZE
    return m.freeze(path,m.digest(path))


def test_only_remaining_work_and_original_scientific_definitions(plan):
    past=m.v1()
    assert plan['phases']==[m.D2,'held'] and list(plan['arms'])==[m.D2]
    for key in ('support','directional_support_sha256','held_roles','held_work',
                'learned_light','policy','lights','steps','compatibility_diffuse'):
        assert plan[key]==past[key]
    assert plan['arms'][m.D2]==dict(past['arms'][m.D2],protocol=m.PROTOCOL)
    assert plan['construction_shader']==m.g13.SHADER
    assert past['construction_shader']==m.g16.SHADER
    auth=m.authorization(plan,'0'*40,'1'*64)
    assert auth['optimizer_updates']==10000 and auth['ambient_optimizer_updates']==0
    assert auth['archived_ambient']['identity']['commit']==m.V1_COMMIT


class Tensor:
    def __init__(self,x,dtype=None):
        self.x=np.asarray(x,dtype=dtype)
        self.dtype=self.x.dtype
        self.shape=self.x.shape

    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.x


def test_generated_d2_initialization_admission_and_learned_dispatch(plan,tmp_path,monkeypatch):
    original=run.v1.trainer_source(m.D2)
    train=next(x for x in ast.parse(original,feature_version=(3,8)).body
               if isinstance(x,ast.FunctionDef) and x.name=='train')
    guarded=next(x for x in train.body if isinstance(x,ast.Try))
    start=next(i for i,x in enumerate(guarded.body) if isinstance(x,ast.Assign)
               and ast.unparse(x).startswith('shader = shader_class('))
    init=guarded.body[start:start+2]
    assert ast.unparse(init[1]).startswith('initial = acquisition.initial_identity(')
    admission=next(deepcopy(x) for x in guarded.body if isinstance(x,ast.With)
                   and any('acquisition.compatibility_light(' in ast.unparse(i.context_expr) for i in x.items))
    work=next(x for x in guarded.body if isinstance(x,ast.FunctionDef) and x.name=='work')
    learned=next(deepcopy(x) for x in work.body if isinstance(x,ast.With)
                 and any('shader_lighting(' in ast.unparse(i.context_expr) for i in x.items))
    admission.body=ast.parse('audit_analytic(shader)').body
    learned.body=ast.parse('audit_learned(shader)').body

    def eval_sites(body,ns):
        exec(compile(ast.fix_missing_locations(ast.Module(body=body,type_ignores=[])),
                     'generated-D2-CPU-fixture','exec'),ns)

    details=contract()
    weights={'material.weight':Tensor(np.arange(12,dtype=np.float32)),
             'outer_light.weight':Tensor([.25],np.float32)}

    class Shader:
        material_variant='A_corrected_core_v1'
        _environment=None

        def __init__(self,cfg,trace):
            self.cfg=dict(deepcopy(details['live_effective_shader']),**cfg)
            self.state=dict(weights,**{KEY:Tensor(list(signature(cfg,self.cfg)),np.uint8)})

        def cuda(self): return self
        def state_dict(self): return self.state

        @contextmanager
        def environment(self,callback,identity):
            assert self._environment is None
            self._environment=(callback,identity)
            try:
                yield
            finally:
                self._environment=None

    reference_state=dict(weights,**{KEY:Tensor(list(bytes.fromhex(details['anchor_signature_hex'])),np.uint8)})
    projected=state_hash(SimpleNamespace(state_dict=lambda:reference_state))
    expected=dict(seed=6033,variant=Shader.material_variant,state_sha256=projected)
    fixture_torch=SimpleNamespace(uint8=np.dtype('uint8'),as_tensor=lambda x,dtype:Tensor(x,dtype),no_grad=nullcontext)
    calls=[]

    def before_gpu(code,ns):
        # Execute the actual generated source and the dispatcher's namespace
        # assignment. Capture only the constructor, identity and light scopes.
        exec(code,ns)

        def probe(args,acquisition):
            args.output=tmp_path/('fixed' if acquisition.f['construction_shader']==m.g13.SHADER else 'prior')
            args.output.mkdir()
            acquisition.storage=OutputBytes(args.output,32*1024)
            actual=Shader(m.g13.SHADER,None)
            acquisition.anchors={m.D2:{'initial':dict(
                state_sha256=state_hash(actual),variant=Shader.material_variant,seed=6033,
                anchor_projection_sha256=projected,live_signature_hex=details['live_signature_hex'],
                anchor_signature_hex=details['anchor_signature_hex'],shared_state_excludes=[KEY])}}
            ns.update(shader_class=Shader,trace=None,expected_initial=expected,state_hash=state_hash,
                      torch=fixture_torch,acquisition=acquisition)
            eval_sites(init,ns)
            shader=ns['shader']
            assert ns['initial']==acquisition.anchors[m.D2]['initial']
            assert m.read(args.output/'initialization-witness.json')['live_state_unchanged']
            assert bytes(shader.state[KEY].numpy()).hex()==details['live_signature_hex']
            state_before=state_hash(shader)

            def audit_analytic(model):
                assert model.cfg['known_environment']==m.g15.LIGHTS['L1']
                assert model._environment is None
                with pytest.raises(SignatureError):
                    acquisition.check_learned_dispatch(model)
                calls.append('analytic')
            def audit_learned(model):
                acquisition.check_learned_dispatch(model)
                assert model.cfg['known_environment']==m.g13.SHADER['known_environment']
                assert model._environment[0](None,None)=='learned MLP'
                calls.append('learned')
            original_field=SimpleNamespace(predict_outer_lights=lambda model,p,d:'learned MLP')
            ns.update(evaluation_scope=lambda *a:nullcontext(),native_tensor_default=lambda *a:nullcontext(),
                      light_path=lambda *a:nullcontext(),lighting_arm=plan['arms'][m.D2]['learned_control'],
                      calibrated=None,field=SimpleNamespace(MCShadingNetwork=original_field),
                      audit_analytic=audit_analytic,audit_learned=audit_learned)
            eval_sites([admission,learned],ns)
            acquisition.check_construction_lights(shader)
            assert state_hash(shader)==state_before
            with pytest.raises(RuntimeError):
                with acquisition.compatibility_light(shader):
                    raise RuntimeError('deliberate fixture exception')
            acquisition.check_construction_lights(shader)
        ns['train']=probe

    monkeypatch.setitem(run.execute_training.__globals__,'exec',before_gpu)
    p=m.paths(plan)
    args=SimpleNamespace(phase=m.D2)
    failed=dict(plan,construction_shader=m.g16.SHADER)
    with pytest.raises(SignatureError,match='Unexpected live material/configuration identity'):
        run.execute_training(failed,args,p)
    run.execute_training(plan,args,p)
    assert calls==['analytic','learned']
    with pytest.raises(SignatureError,match='only D2'):
        run.execute_training(plan,SimpleNamespace(phase=m.AMBIENT),p)


def test_mixed_native_and_offline_endpoints(plan,tmp_path,monkeypatch):
    p=m.paths(plan)
    args=SimpleNamespace(commit='0'*40,freeze_sha256='1'*64,authorization_sha256='2'*64)
    batch=tmp_path/'batch'
    roots=run.endpoint_roots(p,batch)
    assert roots[m.AMBIENT].parent==Path(plan['archived_ambient']['path'])
    assert run.endpoint_roots(m.paths(plan,True),Path('/endpoints'))=={
        m.AMBIENT:Path('/inputs/gate20_v1')/m.AMBIENT,m.D2:Path('/endpoints')/m.D2}
    receipt=run.endpoint_receipt(plan,args,p,roots[m.AMBIENT],m.AMBIENT)
    assert receipt['commit']==m.V1_COMMIT and receipt['optimizer_returns']==10000
    with pytest.raises(SignatureError,match='Foreign Ambient endpoint mount'):
        run.endpoint_receipt(plan,args,p,batch/m.AMBIENT,m.AMBIENT)
    d2=dict(run.endpoint_identity(plan,args,m.D2),arm=m.D2,status='complete',scientific_work_complete=True,
            cleanup_verified=True,optimizer_returns=10000,counters=plan['arms'][m.D2]['work'],
            geometry='oracle',backend=plan['backend'],matched_support=plan['support'])
    roots[m.D2].mkdir(parents=True)
    m.write(roots[m.D2]/'recovery.json',d2)
    assert run.endpoint_receipt(plan,args,p,roots[m.D2],m.D2)==d2
    with pytest.raises(SignatureError,match='Foreign or incomplete'):
        run.endpoint_receipt(plan,args,p,roots[m.AMBIENT],m.D2)

    held=batch/'held'
    held.mkdir()
    reloads={arm:dict(passed=True,input_directions=32768,maximum_absolute=0,relative_L2=0) for arm in m.ARMS}
    captured=dict(protocol=m.PROTOCOL,roles=list(m.ROLES), quadrature_controls=dict(status='pass'),
                  host_peak_RSS=1,elapsed_seconds=1,outputs={},optimizer_returns=0,primary_rays=0,
                  checkpoint_loads=0,counters={},views={},light_reloads=reloads,
                  endpoint_receipts={arm:m.item(root/'recovery.json') for arm,root in roots.items()},
                  endpoint_origins={arm:run.endpoint_identity(plan,args,arm) for arm in roots})
    monkeypatch.setitem(run.verify_held.__globals__,'solve',lambda *args: ({},{}))
    monkeypatch.setattr(run.held.reference,'verified_phase',lambda *args: held)
    m.write(held/'receipt.json',captured)
    assert run.verify_held(plan,args,p,batch)['endpoint_origins']==captured['endpoint_origins']
    (held/'receipt.json').unlink()
    captured['endpoint_origins'][m.AMBIENT]=run.endpoint_identity(plan,args,m.D2)
    m.write(held/'receipt.json',captured)
    with pytest.raises(SignatureError,match='endpoint provenance'):
        run.verify_held(plan,args,p,batch)
