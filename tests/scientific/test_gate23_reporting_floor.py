"""Exercise the pinned native scalar formula with a tiny NumPy stand-in."""
import ast
from types import SimpleNamespace
import numpy as np
from benchmarks import bell_practical_joint_gate23 as m
from experiments.analyze_bell_tensor_gate16 import FLOOR


def test_native_charbonnier_zero_residual_floor():
    source=m.ROOT/'scientific_sources/material_a/network/renderer.py'
    tree=ast.parse(source.read_text())
    renderer=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='NeROMaterialRenderer')
    fn=next(x for x in renderer.body if isinstance(x,ast.FunctionDef) and x.name=='compute_rgb_loss')
    namespace=dict(torch=SimpleNamespace(sqrt=np.sqrt,sum=lambda value,dim:np.sum(value,axis=dim)))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'pinned-native-loss-formula','exec'),namespace)
    value=namespace['compute_rgb_loss'](SimpleNamespace(cfg={'rgb_loss':'charbonier'}),np.zeros((2,3)),np.zeros((2,3)))
    np.testing.assert_array_equal(value,np.full(2,FLOOR))
    assert FLOOR==np.sqrt(.001) and FLOOR!=.001
