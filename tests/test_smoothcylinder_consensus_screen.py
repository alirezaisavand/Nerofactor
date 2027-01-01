import subprocess

import numpy as np
import pytest

from experiments import run_smoothcylinder_consensus as run
from experiments import smoothcylinder_consensus_screen as cpu
from experiments import smoothcylinder_consensus_train as train


def test_interpolation_abstains_across_holes_edges_and_grazing():
    pose = np.column_stack((np.eye(3), np.zeros(3)))
    K = np.array([[100, 0, 4], [0, 100, 4], [0, 0, 1]])
    policy = cpu.g.read(cpu.POLICY_FILE)['construction']
    axis = np.broadcast_to([0., 0., -1.], (3, 3, 3)).copy()
    confidence = np.full((3, 3), .7)
    data = cpu.expand(axis, confidence, 8, 2, 1, pose, K, policy).reshape(8, 8, 4)
    np.testing.assert_allclose(data[1:5, 1:5, 3], .7)
    assert np.count_nonzero(data[..., 3]) == 16
    confidence[0, 0] = 0
    axis[2, 2] = [1., 0., 0.]
    data = cpu.expand(axis, confidence, 8, 2, 1, pose, K, policy).reshape(8, 8, 4)
    assert np.count_nonzero(data[..., 3]) == 8
    assert not data[1:3, 1:3].any() and not data[3:5, 3:5].any()
    axis[:] = [1., 0., 0.]
    assert not cpu.expand(axis, confidence, 8, 2, 1, pose, K, policy).any()


def test_confidence_scales_loss_without_exposing_rendering_weights():
    torch = pytest.importorskip('torch')
    gradients = torch.tensor([[1., .2, 0], [1., .3, 0]], requires_grad=True)
    weights = torch.tensor([[.6, .3], [.2, .1]], requires_grad=True)
    inner = torch.tensor([[True, False], [False, True]])
    vector, mass = train.base.moment(torch, gradients, inner, weights)
    target = torch.tensor([[0., 1., 0], [0., 0., 0]])
    value, used = train.angular(torch, vector, mass, target, torch.tensor([.25, 0.]))
    full, _ = train.angular(torch, vector, mass, target, torch.tensor([1., 0.]))
    empty, absent = train.angular(torch, vector, mass, target, torch.zeros(2))
    grad, opacity = torch.autograd.grad(value, (gradients, weights), allow_unused=True)
    assert torch.allclose(value, .25*full)
    assert used.tolist() == [True, False] and grad[0].norm() > 0 and not grad[1].any()
    assert opacity is None and empty == 0 and not absent.any()


def test_generated_native_dispatch_and_mount():
    assert run.native_entry().__globals__['train'] is train.train
    assert train.generated().__globals__['install'] is train.install
    script = run.launcher()
    subprocess.run(['bash', '-n'], input=script, text=True, check=True)
    assert script == (run.ROOT/run.LAUNCH).read_text()
    assert script.count('dst=/inputs/orientation,readonly') == 1
    assert script.index('launch T-A train') < script.index('dst=/inputs/orientation,readonly') < script.index('cpu_phase pair')
    assert 'dst=/inputs/depth' not in script and 'launch N-A train' not in script


def test_actual_installer_reads_world_target_at_native_pixel(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    torch = pytest.importorskip('torch')
    size = 3
    monkeypatch.setattr(torch.Tensor, 'cuda', lambda x: x)
    monkeypatch.setattr(train.base.sphere, 'W', size)
    monkeypatch.setattr(train.base, 'TARGET', tmp_path)
    monkeypatch.setattr(train.base, 'render_binding', lambda render, _: render)
    monkeypatch.setattr(train.base.sphere.parent, 'state_sha', lambda _: 'initialized')
    def core(self):
        return None
    renderer = SimpleNamespace(NeROShapeRenderer=SimpleNamespace(render_core=core))
    monkeypatch.setitem(sys.modules, 'network', SimpleNamespace(renderer=renderer))
    data = np.zeros((1, size**2, 4), np.float32)
    data[0, 5] = [0, 1, 0, .5]
    np.save(tmp_path/'targets.npy', data)
    run.g.write(tmp_path/'targets.json', dict(cameras=['1'], raster=[size, size], file=run.g.item(tmp_path/'targets.npy')))
    x = torch.tensor([[1., .2, 0]], requires_grad=True)
    network = SimpleNamespace(
        train_ids=['1'], state_dict=dict, train_batch_i=0, cfg={'train_ray_num':1},
        train_imgs_info={'imgs':torch.zeros(1, 3, size, size), 'Ks':torch.eye(3)[None]},
        train_batch={'idxs':torch.tensor([[0]]), 'dirs':torch.tensor([[2.5, 1.5, 1.]])})
    def original(step):
        if train.base.weight(step):
            return {'orientation_moment': (x, torch.ones(1))}
        return {'native': True}
    network.train_step = original
    trainer = SimpleNamespace(network=network, train_losses=[])
    receipt = {'common_geometry_initializer':'geometry'}
    freeze = dict(control=dict(geometry_initializer='geometry', initializer='initialized'),
                  consensus_targets=dict(seal=run.g.item(tmp_path/'targets.json')))
    train.install(trainer, tmp_path, receipt, freeze, None, torch)
    assert network.train_step(999) == {'native': True}
    result = network.train_step(1000)
    loss = trainer.train_losses[0](result, None, 1000)['loss_orientation']
    assert torch.allclose(loss, .005*.5*(1-x[0, 1]/x.norm()))
    assert receipt['orientation']['eligible'] == 1 and receipt['orientation']['eligible_weight'] == .5
    first = torch.autograd.grad(loss, x, create_graph=True)[0]
    assert torch.isfinite(torch.autograd.grad(first.sum(), x)[0]).all()
    assert network.train_step(20000) == {'native': True}
