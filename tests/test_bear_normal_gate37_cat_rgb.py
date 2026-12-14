"""CPU checks for the exact Cat RGB and pre-model StableNormal boundary."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from benchmarks.bell_e11 import linear_to_srgb
from experiments import bear_normal_gate37 as gate
from infrastructure.signatures import SignatureError

V3_FAILURE = 'docs/results/publication_gate37/failed-cat-witness-v3/execution-manifest.json'


@pytest.mark.parametrize('camera',gate.target.CAMERAS)
def test_cat_rgb_is_once_encoded_at_every_pixel(camera):
    f = gate.plan(gate.digest(gate.ROOT/gate.FREEZE))['gate37']
    inputs = f['inputs']
    image,hit,_,clipped = gate.target.verified_cat_input(inputs,camera,f['cat_rgb'][str(camera)])
    actual = np.asarray(image)
    cat = inputs['cat']
    name = f'view-{camera}.npz'
    with np.load(gate.check(Path(cat['root'])/name,cat['files'][name]),allow_pickle=False) as z:
        expected = np.zeros((128,128,3),dtype=np.uint8)
        expected[hit] = linear_to_srgb(z['components'][1,:,0,2])
    np.testing.assert_array_equal(actual,expected)
    assert image.mode=='RGB' and actual.shape==(128,128,3) and actual.dtype==np.uint8
    assert not actual[~hit].any() and clipped==0
    diagnosis = gate.read(gate.ROOT/V3_FAILURE)['file_only_diagnosis']['cat'][str(camera)]
    assert len(np.unique(actual[hit],axis=0))==diagnosis['once_encoded_foreground_distinct_rgb_count']
    assert actual[hit].min(axis=0).tolist()==diagnosis['once_encoded_foreground_channel_min']
    assert actual[hit].max(axis=0).tolist()==diagnosis['once_encoded_foreground_channel_max']


def test_prediction_preflight_rejects_repeat_quantization_before_import(monkeypatch,capsys):
    sha = gate.digest(gate.ROOT/gate.FREEZE)
    f = gate.plan(sha)
    original = gate.target.cat_input

    def double_encoded(inputs,camera):
        image,hit,optical,clipped = original(inputs,camera)
        pixels = np.clip(np.asarray(image),0,1)*255
        return Image.fromarray(pixels,'RGB'),hit,optical,clipped

    def unexpected(*args):
        pytest.fail('Prediction preflight reached the model import after an RGB mismatch')

    monkeypatch.setattr(sys,'argv',['bear_normal_gate37.py','prediction-preflight','--commit','fixture',
        '--freeze-sha256',sha,'--authorization-sha256','fixture'])
    monkeypatch.setattr(gate.normal,'revision',lambda *args:None)
    monkeypatch.setattr(gate,'approval',lambda *args:{})
    monkeypatch.setattr(gate.target,'bind',lambda *args:f['gate37']['inputs'])
    monkeypatch.setattr(gate.target,'cat_input',double_encoded)
    monkeypatch.setattr(gate.target,'prediction_imports',unexpected)
    with pytest.raises(SignatureError,match='Detached Cat camera 0 RGB bytes'):
        gate.main()
    assert not capsys.readouterr().out
    assert not Path(f['prediction_output']).exists()


PREPROCESS_PROBE = """
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import torch

from experiments import bear_normal_gate37 as g

def prohibited(*args,**kwargs):
    raise AssertionError('Unexpected model parameter construction or weight read')

torch.load = prohibited
torch.nn.Module.register_parameter = prohibited
f = g.plan(g.digest(g.ROOT/g.FREEZE))
inputs = f['gate37']['inputs']
v = g.target.v2.plan(inputs['archive']['freeze']['sha256'])
g.target.check_prediction_runtime(v)
pipeline,*_ = g.target.prediction_imports(v)
from stablenormal.pipeline_stablenormal import MarigoldImageProcessor

config = g.read(Path(v['assets'])/'stable-normal-v0-1/vae/config.json')
scale = 2**(len(config['block_out_channels'])-1)
processor = MarigoldImageProcessor(vae_scale_factor=scale)
device = torch.device('cpu')

class BeforeLatentEncoding(Exception):
    pass

def probe(image, seed):
    canonical = processor.load_image_canonical(image,device,torch.float16)
    expected = torch.from_numpy(np.array(image)).permute(2,0,1)[None].to(torch.float16)/255.
    assert torch.equal(canonical,expected)
    stats = dict(canonical_half_min=float(canonical.min()),canonical_half_max=float(canonical.max()))

    # CPU antialiased bilinear interpolation needs float32 in the pinned Torch.
    def preprocess(received,edge,method,device,dtype):
        assert received is image and received.mode=='RGB' and np.asarray(received).dtype==np.uint8
        assert edge==768 and method=='bilinear' and device.type=='cpu' and dtype==torch.float32
        tensor,padding,original = processor.preprocess(received,edge,method,device,dtype)
        stats.update(original_hw=list(original),processed_nchw=list(tensor.shape),padding=list(padding),
                     tensor_dtype=str(tensor.dtype),min=float(tensor.min()),max=float(tensor.max()))
        assert torch.isfinite(tensor).all() and tensor.shape[:2]==(1,3)
        assert -1.<=stats['min']<stats['max']<=1.
        return tensor,padding,original

    def stop(image,latents,generator,ensemble_size,batch_size):
        assert latents is None and ensemble_size==batch_size==1 and generator.initial_seed()==seed
        assert list(image.shape)==stats['processed_nchw'] and image.device.type=='cpu'
        raise BeforeLatentEncoding

    stub = SimpleNamespace(_execution_device=device,dtype=torch.float32,
                           image_processor=SimpleNamespace(preprocess=preprocess),prepare_latents=stop)
    try:
        g.target.v2.run_image(partial(pipeline.__call__,stub),torch,device,image,seed,v['inference'])
    except BeforeLatentEncoding:
        return stats
    raise AssertionError('The preprocessing boundary was not reached')

results = {}
for camera in g.target.CAMERAS:
    image,*_ = g.target.verified_cat_input(inputs,camera,f['gate37']['cat_rgb'][str(camera)])
    row = probe(image,g.target.SEED+camera)
    assert row['original_hw']==[128,128] and row['processed_nchw']==[1,3,768,768]
    assert row['min']==-1. and row['max']<0. and row['padding']==[0,0]
    results[f'Cat {camera}'] = row
bear = next(r for r in inputs['inventory'] if r['camera']==21)
rgb = g.normal.rgb_image(dict(path=str(Path(f['acquisition_root'])/'train/rgb'/bear['filename']),identity=bear['input']))
row = probe(rgb,bear['seed'])
assert row['original_hw']==[1024,768] and row['processed_nchw']==[1,3,768,576]
results['Bear 21'] = row
assert not torch.cuda.is_initialized()
print(json.dumps(results,sort_keys=True))
"""


def preprocess_probe():
    env = dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONNOUSERSITE='1',HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1',XFORMERS_DISABLED='1',OMP_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    python = gate.normal.ASSETS/'venv/bin/python3'
    run = subprocess.run([str(python),'-B','-c',PREPROCESS_PROBE],cwd=gate.ROOT,env=env,
                         text=True,capture_output=True,timeout=60)
    assert run.returncode==0,run.stdout+run.stderr
    return json.loads(run.stdout.splitlines()[-1])


def test_actual_stablenormal_image_preprocessing_stops_before_latents():
    assert set(preprocess_probe())=={'Cat 0','Cat 58','Bear 21'}
