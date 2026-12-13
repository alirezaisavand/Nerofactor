"""CPU checks of the actual V2 RNG scope, replay artifacts and conditional inventory."""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from experiments import stablenormal_gate36_v2 as gate
from infrastructure.signatures import SignatureError


def frozen():
    return gate.plan(gate.digest(gate.ROOT/gate.FREEZE))


def test_frozen_parent_scientific_inputs_and_single_launch():
    f = frozen()
    old = gate.v1.plan(gate.V1_SHA)
    assert f['output']!=old['output'] and not Path(f['output']).exists()
    assert {k:f[k] for k in ('work','resources','models','runtime','bear','bell','admission','assets')}=={
        k:old[k] for k in ('work','resources','models','runtime','bear','bell','admission','assets')}
    assert dict(old['inference'],rng_policy=gate.RNG_POLICY,replay_first=True)==f['inference']
    a = gate.authorization(f,'fixture',gate.digest(gate.ROOT/gate.FREEZE))
    assert a['protocol']==gate.PROTOCOL and a['launches']==1 and a['retries']==0
    assert f['work']['historical_checkpoint_reads']==f['work']['optimizer_updates']==f['work']['independent_rendering']==0


def test_actual_prediction_adapter_reseeds_and_restores_cpu():
    settings = frozen()['inference']
    device = torch.device('cpu')
    image = Image.new('RGB',(4,2))
    tapes = []

    def infer(im, *, generator, **opts):
        assert im is image
        assert opts==dict(processing_resolution=768,num_inference_steps=10,ensemble_size=1,batch_size=1,
                          match_input_resolution=True,output_type='np')
        # Equivalent RNG sites to explicit initial latent and the four native re-noises.
        initial = torch.randn((1,2,4,3),generator=generator)
        draws = [torch.randn_like(initial) for _ in range(4)]
        tapes.append((initial,*draws))
        return SimpleNamespace(prediction=(initial+sum(draws)).numpy())

    with torch.random.fork_rng(devices=[]):
        around_first = torch.random.get_rng_state().clone()
        a,mask_a = gate.run_image(infer,torch,device,image,6033,settings)
        assert torch.equal(torch.random.get_rng_state(),around_first)
        torch.randn(4)
        gate.run_image(infer,torch,device,image,6034,settings)
        torch.randn(13)
        around_repeat = torch.random.get_rng_state().clone()
        b,mask_b = gate.run_image(infer,torch,device,image,6033,settings)
        assert torch.equal(torch.random.get_rng_state(),around_repeat)
    assert all(torch.equal(x,y) for x,y in zip(tapes[0],tapes[2]))
    assert all(not torch.equal(x,y) for x,y in zip(tapes[0],tapes[1]))
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(mask_a,mask_b)


def test_selected_cuda_stream_scope_restores_after_exception(monkeypatch):
    # Use PyTorch's real fork implementation with CPU generators as stand-ins for two devices.
    states = [torch.Generator().manual_seed(s) for s in (33,44)]
    gpu_calls = []
    monkeypatch.setattr(torch.cuda,'get_rng_state',lambda i:states[i].get_state())
    monkeypatch.setattr(torch.cuda,'set_rng_state',lambda state,i:states[i].set_state(state))
    monkeypatch.setattr(torch.cuda,'device',lambda i:(gpu_calls.append(i),nullcontext())[1])
    monkeypatch.setattr(torch.cuda,'manual_seed',lambda seed:states[gpu_calls[-1]].manual_seed(seed))
    cpu_torch = SimpleNamespace(random=torch.random,cuda=torch.cuda,Generator=lambda device:torch.Generator())
    before = [g.get_state().clone() for g in states]
    old = torch.random.get_rng_state().clone()
    with pytest.raises(RuntimeError,match='fixture abort'):
        with gate.case_rng(cpu_torch,torch.device('cuda:1'),6033) as explicit:
            assert states[1].initial_seed()==explicit.initial_seed()==6033
            assert torch.random.default_generator.initial_seed()==6033
            assert torch.equal(states[0].get_state(),before[0])
            torch.randn(3,generator=states[1])
            torch.randn(5)
            raise RuntimeError('fixture abort')
    assert gpu_calls==[1]
    assert torch.equal(torch.random.get_rng_state(),old)
    assert all(torch.equal(g.get_state(),state) for g,state in zip(states,before))


@pytest.mark.parametrize('failure',(False,True))
def test_complete_inventory_is_conditioned_on_saved_evidence(tmp_path,failure):
    f = frozen()
    d = tmp_path/'predictions'
    d.mkdir()
    execution = dict(protocol=gate.PROTOCOL,commit='fixture',freeze_sha256='fixture',authorization_sha256='fixture')
    normal = np.array([[[0.,0.,1.],[1.,0.,0.]]],dtype=np.float32)
    valid = np.ones((1,2),bool)
    calls = []
    log = tmp_path/'inference-timings.jsonl'
    def timer(label,cb):
        return gate.measure(torch,torch.device('cpu'),log,label,cb)
    _,loading = timer('model-load',lambda:None)

    def run(label, src, seed):
        calls.append((label,seed))
        if label==gate.REPLAY_CASE+'-replay':
            assert (d/(gate.REPLAY_CASE+'.npz')).is_file()
        if len(calls)>2:
            assert not failure and gate.read(tmp_path/'replay.json')['passed']
            assert (tmp_path/'replay-bell-0-L0.npz').is_file()
        def callback():
            n,m = normal.copy(),valid.copy()
            if failure and len(calls)==2:
                n[0,0] = [0.,1.,0.]
                n[0,1] = [0.,0.,0.]
                m[0,1] = False
            return n,m
        return timer(label,callback)

    if failure:
        with pytest.raises(SignatureError,match='exact|numeric replay'):
            gate.complete_inventory(f,tmp_path,execution,run,loading)
        assert len(calls)==2 and len(list(d.iterdir()))==1
        assert not (tmp_path/'predictions.json').exists()
        r = gate.read(tmp_path/'replay.json')
        c = r['comparison']
        assert not c['vector_equal'] and not c['mask_equal']
        assert c['differing_components']==3 and c['differing_mask_pixels']==1 and c['max_abs_component_difference']==1
        assert c['common_valid_angles_deg']['maximum']==pytest.approx(90.)
        assert r['primary']['seconds']>=0 and r['replay']['seconds']>=0
    else:
        gate.complete_inventory(f,tmp_path,execution,run,loading)
        assert len(calls)==31 and len(list(d.iterdir()))==30
        assert dict(calls)['bell-0-L0']==dict(calls)['bell-0-L1']==6033
        r = gate.read(tmp_path/'replay.json')
        assert r['comparison']['common_valid_angles_deg']['maximum']==0.
        gate.check_replay(tmp_path,execution)
        with pytest.raises(SignatureError,match='Detached Gate 36 V2 replay'):
            gate.check_replay(tmp_path,dict(execution,commit='different-v1-or-v2'))
    assert calls[:2]==[('bell-0-L0',6033),('bell-0-L0-replay',6033)]
    assert len(log.read_text().splitlines())==len(calls)+1
    assert (tmp_path/'replay-bell-0-L0.npz').is_file()


def test_failed_call_writes_timing_before_propagating(tmp_path):
    def fail():
        raise RuntimeError('fixture failure')
    log = tmp_path/'timings.jsonl'
    with pytest.raises(RuntimeError,match='fixture failure'):
        gate.measure(torch,torch.device('cpu'),log,'bell-0-L0-replay',fail)
    row = json.loads(log.read_text())
    assert row['status']=='failed' and row['seconds']>=0 and 'cuda_peak_allocated' in row


def test_cli_preflight_pins_runtime_and_launcher_freeze(tmp_path, monkeypatch, capsys):
    f = frozen()
    sha = gate.digest(gate.ROOT/gate.FREEZE)
    auth = tmp_path/'authorization.json'
    gate.write(auth,gate.authorization(f,'fixture',sha))
    monkeypatch.setattr(gate.sys,'argv',['gate36','preflight','--commit','fixture',
                        '--freeze-sha256',sha,'--authorization',str(auth)])
    monkeypatch.setattr(gate.sys,'executable',str(gate.v1.ASSETS/'venv/bin/python3'))
    monkeypatch.setattr(gate.platform,'python_version',lambda:f['resources']['python'])
    monkeypatch.setattr(gate,'version',f['runtime'].__getitem__)
    checks = []
    monkeypatch.setattr(gate.v1,'revision',lambda root,commit:checks.append((root,commit)))
    monkeypatch.setattr(gate.v1,'data_files',lambda f:checks.append('data'))
    monkeypatch.setattr(gate.v1,'model_files',lambda f:checks.append('models'))
    gate.main()
    assert capsys.readouterr().out.strip()==f['output']
    assert checks==[(gate.ROOT,'fixture'),'data','models']
    launcher = (gate.ROOT/'experiments/run_stablenormal_gate36_v2.sh').read_text()
    assert f'cp {gate.FREEZE} "$out/freeze.json"' in launcher
