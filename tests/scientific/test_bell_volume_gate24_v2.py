from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import bell_volume_gate24_v2 as diagnostic
from infrastructure.signatures import SignatureError


@pytest.fixture
def camera(monkeypatch):
    matmul=SimpleNamespace(allow_tf32=True)
    runtime=SimpleNamespace(backends=SimpleNamespace(cuda=SimpleNamespace(matmul=matmul)))
    monkeypatch.setattr(torch.Tensor,'cuda',lambda tensor:tensor.clone())
    monkeypatch.setattr(diagnostic,'cuda_factories',lambda _:nullcontext())
    pixels=np.array([1])
    refs={'origins':np.array([[0.,0.,0.],[1.,2.,3.]]),
          'directions':np.array([[1.,0.,0.],[0.,1.,0.]])}
    cpu=tuple(torch.from_numpy(refs[k][pixels]).float() for k in ('origins','directions')) + (
        torch.ones((1,1)),torch.ones((1,1))*3,torch.zeros((1,3,4)))
    monkeypatch.setattr(diagnostic,'cpu_prefix',lambda *args:(cpu,{},torch.zeros((1,3,4))))
    return runtime,pixels,refs,cpu


def test_default_cuda_error_is_diagnostic_only(camera,tmp_path):
    runtime,pixels,refs,cpu=camera
    matmul=runtime.backends.cuda.matmul
    calls=[]
    def process(batch,pose):
        calls.append(matmul.allow_tf32)
        shift=1e-3 if matmul.allow_tf32 else 0.
        return (cpu[0]+shift,*cpu[1:])
    net=SimpleNamespace(_process_ray_batch=process)
    receipt={'runtime':{'matmul_allow_tf32':True}}
    values=diagnostic.camera_witness(net,None,pixels,refs,runtime,tmp_path,receipt)
    replay=diagnostic.verify_camera(tmp_path,receipt,refs,pixels,
                                   dict(zip(diagnostic.NAMES,[x.numpy() for x in values])))
    assert calls==[True,False] and matmul.allow_tf32
    assert not replay['ray_errors']['default_cuda']['passed']
    assert replay['ray_errors']['cuda_tf32_disabled']['passed']
    with pytest.raises(AssertionError):
        diagnostic.verify_camera(tmp_path,receipt,refs,pixels,dict(origins=cpu[0].numpy()+1,directions=cpu[1].numpy()))


def test_failing_adopted_rays_saved_before_admission(camera,tmp_path):
    runtime,pixels,refs,cpu=camera
    cpu[0][:]=float('nan')
    net=SimpleNamespace(_process_ray_batch=lambda *args:cpu)
    receipt={}
    with pytest.raises(SignatureError,match='differ from archive'):
        diagnostic.camera_witness(net,None,pixels,refs,runtime,tmp_path,receipt)
    data=diagnostic.b.read(tmp_path/'camera-witness.json')
    assert data['ray_errors']['adopted']['origin'] is None and not data['ray_errors']['adopted']['passed']
    assert receipt['camera_witness']==diagnostic.b.item(tmp_path/'camera-witness.json')
    with np.load(tmp_path/'camera-witness.npz',allow_pickle=False) as arrays:
        assert np.isnan(arrays['adopted_origins']).all()


def test_scoped_matmul_restore_after_probe_exception(camera,tmp_path):
    runtime,pixels,refs,cpu=camera
    matmul=runtime.backends.cuda.matmul
    def process(batch,pose):
        if not matmul.allow_tf32:
            raise RuntimeError('camera probe interrupted')
        return (cpu[0]+1e-3,*cpu[1:])
    with pytest.raises(RuntimeError,match='camera probe interrupted'):
        diagnostic.camera_witness(SimpleNamespace(_process_ray_batch=process),None,pixels,refs,runtime,tmp_path,{})
    assert matmul.allow_tf32
    data=diagnostic.b.read(tmp_path/'camera-witness.json')
    assert set(data['ray_errors'])=={'cpu','adopted','default_cuda'}
    assert data['matmul_allow_tf32_before']==data['matmul_allow_tf32_after']==True
