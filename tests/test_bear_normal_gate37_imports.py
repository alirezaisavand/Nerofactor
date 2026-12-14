"""Gate 37 import-only regression in the actual prediction and verifier interpreters."""
import json
import os
from pathlib import Path
import subprocess

from experiments import bear_normal_gate37 as gate

PREDICTION = gate.normal.ASSETS/'venv/bin/python3'
VERIFIER = '/home/isavand/farima/bin/python3'
ENV = dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONNOUSERSITE='1',HF_HUB_OFFLINE='1',
           TRANSFORMERS_OFFLINE='1',XFORMERS_DISABLED='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
           OPENBLAS_NUM_THREADS='4')


def run(interpreter, source):
    return subprocess.run([str(interpreter),'-B','-c',source],cwd=gate.ROOT,env=ENV,
                          text=True,capture_output=True,timeout=60)


PREDICTION_IMPORTS = """
import inspect
from importlib.metadata import version
import json
from pathlib import Path
import sys
before = list(sys.path)
from experiments import bear_normal_gate37 as g
foreign = str(g.ANACONDA_SITE_PACKAGES)
assert foreign in before and foreign in sys.path
f = g.plan(g.digest(g.ROOT/g.FREEZE))
v = g.target.v2.plan(f['gate37']['inputs']['archive']['freeze']['sha256'])
g.target.check_prediction_runtime(v)
import torch
def prohibited(*args,**kwargs):
    raise AssertionError('Unexpected model construction or weight read')
torch.load = prohibited
torch.nn.Module.register_parameter = prohibited
symbols = g.target.prediction_imports(v)
names = ('StableNormalPipeline','YOSONormalsPipeline','HEURI_DDIMScheduler','dinov2_vitl14',
         'ControlNetVAEModel','DINOControlNetVAEModel','transformers','regex')
assert tuple(obj.__name__.split('.')[-1] for obj in symbols)==names
assert foreign in sys.path and Path(sys.executable).absolute()==g.normal.ASSETS/'venv/bin/python3'
assert not torch.cuda.is_initialized() and 'open3d' not in sys.modules
print(json.dumps(dict(executable=sys.executable,anaconda_path_retained=True,
    transformers=version('transformers'),regex=version('regex'),origins={
        name:inspect.getfile(obj) for name,obj in zip(names,symbols)}),sort_keys=True))
"""

VERIFIER_IMPORTS = """
import json
import sys
foreign = '/usr/local/anaconda3/lib/python3.11/site-packages'
injected = foreign not in sys.path
if injected:
    sys.path.append(foreign)
from experiments import bear_normal_gate37 as g
assert 'open3d' not in sys.modules
assert foreign in sys.path
verify = g.geometry_verifier()
import open3d
import numpy
assert foreign not in sys.path
assert verify.__module__=='experiments.analyze_bear_normal_gate37'
assert open3d.__version__=='0.19.0' and numpy.__version__=='2.2.6'
assert hasattr(open3d.t.geometry,'RaycastingScene')
assert 'stablenormal.pipeline_stablenormal' not in sys.modules
print(json.dumps(dict(executable=sys.executable,anaconda_path_excluded=True,open3d=open3d.__version__,
    numpy=numpy.__version__,open3d_file=open3d.__file__,numpy_file=numpy.__file__,
    fixture_injected_anaconda_path=injected,cpu_ray_scene=True,verifier=verify.__module__),sort_keys=True))
"""


def test_prediction_and_cpu_verifier_isolate_only_the_verifier():
    for interpreter,source in ((PREDICTION,PREDICTION_IMPORTS),(VERIFIER,VERIFIER_IMPORTS)):
        result = run(interpreter,source)
        assert result.returncode==0,result.stdout+result.stderr
        assert json.loads(result.stdout.splitlines()[-1])['executable']==str(interpreter)


def test_prediction_preflight_stops_before_emitting_output_when_regex_is_hidden():
    result = run(PREDICTION,"""
import os
import sys
from unittest.mock import patch
from experiments import bear_normal_gate37 as g
foreign = str(g.ANACONDA_SITE_PACKAGES)
assert foreign in sys.path
sys.path.remove(foreign)
assert os.environ['CUDA_VISIBLE_DEVICES']==''
sha = g.digest(g.ROOT/g.FREEZE)
f = g.plan(sha)
inputs = f['gate37']['inputs']
sys.argv = ['bear_normal_gate37.py','prediction-preflight','--commit','fixture',
            '--freeze-sha256',sha,'--authorization-sha256','fixture']
with patch.object(g.normal,'revision'),patch.object(g,'approval'), \
     patch.object(g.target,'bind',return_value=inputs),patch.object(g.normal,'model_files'):
    g.main()
""")
    assert result.returncode!=0
    assert 'PackageNotFoundError' in result.stderr and 'regex' in result.stderr
    assert 'prediction_imports' in result.stderr
    assert not result.stdout.strip()
