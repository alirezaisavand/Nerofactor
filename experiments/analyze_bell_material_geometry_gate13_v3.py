"""Use the frozen file-only analyzer with the v3 orientation replay repair."""
import inspect
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_material_geometry_gate13_v3 as m
from experiments.analyze_donut_heterogeneous_training_v1 import read_endpoint
from infrastructure.bell_orientation_replay_gate13 import OrientationReplay


def endpoint_reader(replay):
    code = inspect.getsource(read_endpoint)
    old = "        np.testing.assert_allclose(saved[k],v,atol=2e-12,rtol=0)"
    new = """        if k=='orientation_degrees':
            dot=np.clip(abs((np.where(mx>=my,t,b)*view['axis'][i]).sum(1)),0,1)
            orientation_replay.check(saved[k],v,dot)
        elif v.dtype==bool:
            np.testing.assert_array_equal(saved[k],v)
        else:
            np.testing.assert_allclose(saved[k],v,atol=2e-12,rtol=0)
    errors['orientation_degrees']=saved['orientation_degrees']"""
    m.require(code.count(old) == 1, 'Expected one inherited metric replay site')
    namespace = dict(read_endpoint.__globals__, orientation_replay=replay)
    exec(compile(code.replace(old, new, 1), 'gate13-v3-read-endpoint', 'exec'), namespace)
    return namespace['read_endpoint']


def main():
    path = m.ROOT/'experiments/analyze_bell_material_geometry_gate13.py'
    code = path.read_text()
    changes = [
        ('from benchmarks import bell_material_geometry_gate13 as m',
         'from benchmarks import bell_material_geometry_gate13_v3 as m'),
        ('from experiments.analyze_donut_heterogeneous_training_v1 import read_endpoint',
         'read_endpoint = endpoint_reader(orientation_replay)'),
        ('                val,common=physical(a,d)',
         "                val,common=physical(a,d)\n                val['orientation_receiving']=errors['orientation_degrees']"),
        ("    m.write(output/'artifact-manifest.json',",
         "    m.write(output/'orientation-replay.json',orientation_replay.report())\n    m.write(output/'artifact-manifest.json',"),
    ]
    for old, new in changes:
        m.require(code.count(old) == 1, f'Expected one Gate 13 analyzer site: {old}')
        code = code.replace(old, new, 1)
    exec(compile(code, 'gate13-v3-file-only', 'exec'),
         dict(__name__='__main__', __file__=str(path), endpoint_reader=endpoint_reader,
              orientation_replay=OrientationReplay()))


if __name__ == '__main__':
    main()
