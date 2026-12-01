"""Exercise the real emitted trainer finalization before any model construction."""
import ast
from types import SimpleNamespace

import pytest

from benchmarks import bell_illumination_gate15_v2 as m
from experiments import bell_illumination_gate15_v2 as continuation
from experiments.train_bell_illumination_gate15 import trainer_source
from infrastructure.signatures import SignatureError


def test_generated_finalization_checks_continuation_freeze_then_dataset():
    generated = ast.parse(trainer_source(), filename='bell-illumination-gate15')
    blocks = [node for node in ast.walk(generated) if isinstance(node, ast.If)
              and isinstance(node.test, ast.Name) and node.test.id == 'heterogeneous'
              and any(isinstance(value, ast.Attribute) and value.attr == 'freeze'
                      for stmt in node.body for value in ast.walk(stmt))]
    assert len(blocks) == 1
    boundary = compile(ast.Module(body=blocks,type_ignores=[]),'gate15-finalization','exec')
    acq = object.__new__(continuation.Acquisition)
    calls = []
    acq.dataset = lambda *args: calls.append(args)
    path = m.ROOT/m.FREEZE
    f = m.read(path)

    def finalization(path,sha,suffix='continuation'):
        args = SimpleNamespace(freeze=path,freeze_sha256=sha,
                               benchmark='oracle',admission='admitted',verification='verified')
        work = f['arms']['L01']['work']
        exec(boundary,dict(heterogeneous=True,hetero=acq,freeze=suffix,args=args,
                           require=m.require,report={'counters':work},bound={'work':work}))

    finalization(path,m.digest(path))
    assert calls==[('continuation','oracle','admitted','verified')]
    for foreign in (m.ROOT/m.original.FREEZE,m.ROOT/m.parent.FREEZE):
        with pytest.raises(SignatureError,match='Foreign Gate 15 continuation freeze'):
            finalization(foreign,m.digest(foreign))
    with pytest.raises(SignatureError,match='Foreign Gate 15 continuation freeze'):
        finalization(path,m.V1_SHA)
    assert len(calls)==1


def test_continuation_reuses_bound_recipe_and_compiles_exact_overlays():
    source = m.original.freeze(m.V1_SHA)
    f = m.read(m.ROOT/m.FREEZE)
    assert f['phases']==['L01','held'] and f['new_reference_work']==f['new_sensitivity_work']==0
    assert f['arms']=={'L01':dict(source['arms']['L01'],protocol=m.PROTOCOL)}
    for name in ('training_schedule','held_work','training_exposures','support','convergence','lighting',
                 'reserved_unseen_illumination','base_grids','refinement_grids'):
        assert f[name]==source[name]
    assert continuation.render().__name__=='execute'
    assert continuation.verify_l01().__name__=='verify_training'
    assert continuation.compare().__name__=='analyze'
