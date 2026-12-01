"""Focused CPU checks of finalization and shared held quadrature assembly."""
import ast
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import bell_tensor_gate16 as m
from experiments.bell_tensor_held_gate16 import solve
from experiments.train_bell_tensor_gate16 import Acquisition,trainer_source
from infrastructure.signatures import SignatureError


def test_generated_finalization_binds_only_gate16():
    tree=ast.parse(trainer_source())
    blocks=[n for n in ast.walk(tree) if isinstance(n,ast.If)
            and isinstance(n.test,ast.Name) and n.test.id=='heterogeneous'
            and any(isinstance(v,ast.Attribute) and v.attr=='freeze' for b in n.body for v in ast.walk(b))]
    assert len(blocks)==1
    code=compile(ast.Module(body=blocks,type_ignores=[]),'gate16-finalization','exec')
    acq=object.__new__(Acquisition)
    calls=[]
    acq.dataset=lambda *args:calls.append(args)
    path=m.ROOT/m.FREEZE
    work=m.read(path)['arms']['Final-Chart']['work']
    def run(path,sha):
        args=SimpleNamespace(freeze=path,freeze_sha256=sha,benchmark='oracle',admission='a',verification='v')
        exec(code,dict(heterogeneous=True,hetero=acq,freeze='gate16',args=args,require=m.require,
                       report={'counters':work},bound={'work':work}))
    run(path,m.digest(path))
    assert calls==[('gate16','oracle','a','v')]
    with pytest.raises(SignatureError,match='Foreign Gate 16'):
        run(m.ROOT/m.g15.FREEZE,m.PRIOR_SHA)
    with pytest.raises(SignatureError,match='Foreign Gate 16'):
        run(path,m.PRIOR_SHA)
    assert len(calls)==1


@pytest.mark.parametrize('light',('L1','third'))
def test_shared_refinement_accounts_for_every_role(light):
    roles=m.ROLES[light]
    pixels=np.array([3,9,10])
    calls=[]
    def fetch(ids,grid,kind):
        calls.append((kind,grid,ids['pixels'].tolist()))
        n=len(ids['pixels'])
        z=np.full((n,len(roles),3,3),.12)
        if grid==512:
            z[1,-1,1]=.13
        z[:,:,2]=z[:,:,0]+z[:,:,1]
        return dict(pixels=ids['pixels'],components=z,grid=np.array(grid),visibility=np.full(n,17,np.int64))

    state,refined,gates=solve(pixels,fetch,roles,0)
    assert refined==[9] and set(gates)==set(roles)
    assert all(gate['passed'] for pair in gates.values() for gate in pair.values())
    assert calls==[('base',256,[3,9,10]),('base',512,[3,9,10]),('pixel-9',1024,[9]),('pixel-9',2048,[9])]
    assert state['components'].shape==(2,3,len(roles),3,3)
