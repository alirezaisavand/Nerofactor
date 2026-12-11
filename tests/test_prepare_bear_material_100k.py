import ast
from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest
import torch

from benchmarks.bell_dense_known_l2_v1 import index_batches
from experiments.bear_gate31_adapters import material_train
from experiments.prepare_bear_material_100k import (
    BATCH, END, ENDPOINTS, FIRST, REPLAY, SEED, SuffixPositions, expected_saved_sampler, index_stream,
    replay_gate, restore_payload, stream_hash, trainer_source, workload,
)
from infrastructure.signatures import SignatureError


def test_suffix_and_sampler_preserve_epoch_boundary(tmp_path):
    size,batch=25,4
    expected=list(index_batches(size,SEED,17,batch))
    got=list(index_stream(size,6,17,batch=batch))
    assert all(np.array_equal(a,b) for a,b in zip(got,expected[6:]))
    state,order,cursor=expected_saved_sampler(size,6,batch=batch)
    assert cursor==24 and np.array_equal(order[:4],expected[0])
    r=np.random.RandomState()
    r.set_state(state)
    assert np.array_equal(r.permutation(size)[:4],expected[6])
    observed=SuffixPositions(np.arange(size),tmp_path,6,17,batch=batch)
    for row in got:
        np.testing.assert_array_equal(observed[row],row)
    observed.verify(stream_hash(size,6,17,batch=batch))


def test_generated_update_body_keeps_original_arithmetic():
    def loop(code):
        tree=ast.parse(code)
        return next(n for n in ast.walk(tree) if isinstance(n,ast.For)
                    and isinstance(n.target,ast.Name) and n.target.id=='step')
    original,resumed=map(loop,(material_train(),trainer_source()))
    assert len(original.body)==len(resumed.body)
    assert [ast.dump(x) for x in original.body[:-1]]==[ast.dump(x) for x in resumed.body[:-1]]
    assert isinstance(original.body[-1],ast.If) and isinstance(resumed.body[-1],ast.If)
    assert list(map(ast.dump,original.body[-1].body))==list(map(ast.dump,resumed.body[-1].body))
    assert 'WarmUpCosLR(dict(end_warm=1000,end_iter=100000))' in trainer_source()


def test_exact_optimizer_work_for_suffix_and_replay():
    w=workload(FIRST,END,ENDPOINTS)
    assert w['optimizer_updates']==90000 and w['fitting_observations']==46080000
    assert w['shader_calls']==90840 and w['component_reverse_sweeps']==225
    assert workload(*REPLAY,())['shadow_rays']==2*BATCH*1536


def test_replay_checks_two_rows_and_all_tape_bytes():
    expected=dict(sampling=[{'step':8000},{'step':8001}],
                  gaussian=[{'seed':603308000},{'seed':603308001}],
                  scalar_rows=[{'loss':.02,'update':8001},{'loss':.027,'update':8002}])
    replay_gate(expected,expected['sampling'],expected['gaussian'],expected['scalar_rows'])
    rows=deepcopy(expected['scalar_rows'])
    rows[1]['loss']+=.0001
    with pytest.raises(SignatureError,match='Replay numerical difference'):
        replay_gate(expected,expected['sampling'],expected['gaussian'],rows)


class CUDARngFixture:
    """One CPU generator mimics the serialized CUDA-state interface in the CPU test."""
    def __init__(self,seed):
        self.generator=torch.Generator().manual_seed(seed)
    def set_rng_state_all(self,states):
        self.generator.set_state(states[0])
    def get_rng_state(self,device=0):
        assert device==0
        return self.generator.get_state()


class TorchFixture:
    def __init__(self,seed):
        self.cuda=CUDARngFixture(seed)
    def __getattr__(self,name):
        return getattr(torch,name)


def test_live_amsgrad_state_reproduces_uninterrupted_next_update():
    from experiments.prepare_bear_material_100k import POOL
    torch.manual_seed(17)
    a=torch.nn.Linear(2,1)
    ao=torch.optim.Adam(a.parameters(),lr=.0005,amsgrad=True,eps=1e-4)
    live=TorchFixture(6033)
    rng=np.random.RandomState(SEED)
    order=rng.permutation(POOL)
    cursor=0
    def train(model,opt,fixture,rng,order,cursor,step):
        inputs=torch.rand((4,2))+torch.rand((4,2),generator=fixture.cuda.generator)
        outputs=model(inputs)
        target=torch.as_tensor(order[cursor:cursor+BATCH][:4]%31,dtype=outputs.dtype)/31.
        opt.zero_grad()
        opt.param_groups[0]['lr']=.0005-1e-7*step
        loss=(outputs.flatten()-target).square().mean()
        loss.backward()
        opt.step()
        return loss.detach()
    for step in range(3):
        train(a,ao,live,rng,order,cursor,step)
        cursor+=BATCH
    tags=dict(protocol='fixture',variant='fixture',arm='fixture',benchmark_sha256='fixture',
              freeze_sha256='fixture',completed_updates=3)
    payload=dict(tags,network_state_dict=deepcopy(a.state_dict()),optimizer_state_dict=deepcopy(ao.state_dict()),
                 torch_RNG=torch.get_rng_state().clone(),CUDA_RNG=[live.cuda.get_rng_state().clone()],
                 sample_RNG=rng.get_state(),sample_order=order,sample_cursor=cursor)
    truth=train(a,ao,live,rng,order,cursor,3)
    b=torch.nn.Linear(2,1)
    bo=torch.optim.Adam(b.parameters(),lr=.0005,amsgrad=True,eps=1e-4)
    resumed=TorchFixture(0)
    rr=np.random.RandomState(0)
    recovered,after=restore_payload(payload,tags,b,bo,rr,resumed,
        expected_rng=sha256(payload['CUDA_RNG'][0].numpy().tobytes()).hexdigest(),previous_lr=.0005-2e-7)
    assert torch.equal(train(b,bo,resumed,rr,recovered,after,3),truth)
    assert all(torch.equal(a.state_dict()[k],b.state_dict()[k]) for k in a.state_dict())
    for p,q in zip(a.parameters(),b.parameters()):
        for k in ('step','exp_avg','exp_avg_sq','max_exp_avg_sq'):
            assert torch.equal(ao.state[p][k],bo.state[q][k])


def test_absolute_tape_observer_at_a_replay_boundary(tmp_path):
    import json
    from types import SimpleNamespace
    from experiments.prepare_bear_material_100k import suffix_sampling_class

    class Sample:
        device='cuda:0'
        dtype='torch.float32'
        def __init__(self,shape):
            self.shape=shape

    class FakeTorch:
        float32="torch.float32"
        def __init__(self):
            self.state=0
            self.cuda=SimpleNamespace(get_rng_state=lambda i:torch.tensor([self.state],dtype=torch.uint8))
        def rand(self,*shape,**kw):
            self.state+=1
            return Sample(shape[0] if len(shape)==1 and isinstance(shape[0],tuple) else shape)
        normal=rand
        def randn(self,*shape,**kw):
            return Sample(shape[0])

    tape=suffix_sampling_class(8000,8001)(tmp_path,603300000)
    fake=FakeTorch()
    with tape.step(8000,fake):
        fake.rand(512,1024)
        fake.rand(512,1024)
        fake.rand(512,1,1)
        fake.rand(512,1)
        fake.normal(512,1)
        fake.randn((512,1024,3),generator=SimpleNamespace(initial_seed=lambda:603308000))
    tape.close()
    assert json.loads(tape.path.read_text())['step']==8000
    assert json.loads(tape.gaussian.read_text())['seed']==603308000
