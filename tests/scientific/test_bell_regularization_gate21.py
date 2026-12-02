"""CPU-only tests of the generated objective and approval boundaries."""
import ast
import numpy as np
import pytest

from benchmarks import bell_regularization_gate21 as m
from experiments import bell_regularization_gate21 as run
from experiments import bell_joint_gate20 as original
from infrastructure.signatures import SignatureError


def test_generated_objective_excludes_white_but_preserves_probe():
    torch = pytest.importorskip('torch')
    candidate = ast.parse(run.trainer_source(m.AMBIENT))
    control = ast.parse(original.trainer_source(m.AMBIENT))
    names = {'training_objective'}
    uses = {}
    for tree in (control,candidate):
        scope = {}
        selected = [n for n in ast.walk(tree)
                    if (isinstance(n,ast.FunctionDef) and n.name in names)
                    or (isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)
                        and n.targets[0].id in ('include_diffuse_white','probe_diffuse_white','loss')
                        and (n.targets[0].id!='loss' or isinstance(n.value,ast.Call)
                             and getattr(n.value.func,'id',None)=='training_objective'))]
        # The assignment to `loss` is the actual generated training dispatch.
        base,prior,white = [torch.tensor(x,requires_grad=True) for x in (2.,.1,.3)]
        for n in selected:
            if isinstance(n,ast.FunctionDef):
                exec(compile(ast.Module(body=[n],type_ignores=[]),'objective','exec'),scope)
        scope.update(ablation=None,photo=base,reg=prior,white=white)
        for n in selected:
            if isinstance(n,ast.Assign):
                exec(compile(ast.Module(body=[n],type_ignores=[]),'fit-dispatch','exec'),scope)
        grads = torch.autograd.grad(scope['loss'],(base,prior,white),allow_unused=True)
        uses[id(tree)] = (scope['probe_diffuse_white'],tuple(None if g is None else float(g) for g in grads))
    assert uses == {id(control):(True,(1.,1.,1.)), id(candidate):(True,(1.,1.,None))}


def test_offline_objective_rejects_white_leak():
    updates = (1,*m.STEPS[1:])
    photo = np.float32(.04)
    prior = np.float32(.009)
    rows = [dict(completed_updates=step,RGB_loss=float(photo),material_prior=float(prior),
                 optimization_loss=float(photo+prior),diffuse_white_prior=.01,
                 gradient_interactions={'terms':{'diffuse_white':{'gradient_l2':.2}}}) for step in updates]
    run.verify_objective(rows)
    rows[0]['optimization_loss'] += rows[0]['diffuse_white_prior']
    with pytest.raises(SignatureError,match='leaked'):
        run.verify_objective(rows)


def test_exact_freeze_and_derived_work():
    freeze = m.ROOT/m.FREEZE
    sha = m.digest(freeze)
    f = run.Acquisition.freeze(freeze,sha)
    with pytest.raises(SignatureError,match='Foreign Gate 21'):
        run.Acquisition.freeze(m.ROOT/m.original.FREEZE,m.completed.V1_SHA)
    baseline = m.completed.v1()
    old = baseline['arms'][m.AMBIENT]
    new = f['arms'][m.AMBIENT]
    assert {k:v for k,v in new.items() if k in old and k not in ('protocol','trainer_sha256')} == {
        k:v for k,v in old.items() if k not in ('protocol','trainer_sha256')}
    assert f['policy']==baseline['policy'] and f['support']==baseline['support']
    assert f['training_exposures']=={m.AMBIENT:5120000}
    assert f['held_roles']==[f'{m.AMBIENT}/{light}' for light in ('estimated','L1','third')]
    assert f['held_work']['BRDF_point_directions']==f['held_work']['shadow_directions']
    assert f['held_work']['component_point_directions']==3*f['held_work']['shadow_directions']
    auth = m.authorization(f,'a'*40,sha)
    assert auth['optimizer_updates']==10000 and auth['control_optimizer_updates']==0
    assert auth['objective_terms']==m.TERMS and auth['historical_checkpoint_loading'] is False


def test_single_field_native_held_dispatch():
    calls = []
    captured_globals = run.held_integrator.__globals__
    native, = m.ARMS
    integrator = run.held_integrator({'L1':None,'third':None},{native:lambda tape: calls.append(tape)})
    assert captured_globals['m'] is m
    g = integrator.__globals__['g']
    assert g.ARMS==(native,)
    assert g.ROUTES==[[(0,native),(1,'L1'),(2,'third')]]
    assert tuple(g.ROLES)==m.ROLES
