"""Confidence-weighted orientation hook for original V2 T-A."""
import json
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import numpy as np

from benchmarks.bell_nero_gate29 import check, item, read
from experiments import smoothcylinder_normal_train as base
from infrastructure.signatures import require


def angular(torch, vector, mass, target, confidence):
    length = torch.linalg.norm(vector, dim=-1)
    eligible = ((confidence > 0) & (mass >= base.MASS_MIN)
                & (length.detach() >= base.COHERENCE_MIN*mass))
    cosine = (vector*target).sum(-1)/length.clamp_min(1e-4)
    line = (1-cosine.clamp(-1, 1))*confidence*eligible
    return line.sum()/eligible.sum().clamp_min(1), eligible


def install(trainer, out, receipt, freeze, args, torch):
    from network import renderer

    net = trainer.network
    control = freeze['control']
    require(receipt['common_geometry_initializer'] == control['geometry_initializer']
            and base.sphere.parent.state_sha(net.state_dict()) == control['initializer'],
            'Historical T-A initializer mismatch')
    seal = freeze['consensus_targets']['seal']
    path = check(base.TARGET/'targets.json', seal)
    target = read(path)
    size = base.sphere.W
    require(target['cameras'] == list(net.train_ids) and target['raster'] == [size, size]
            and tuple(net.train_imgs_info['imgs'].shape[-2:]) == (size, size)
            and {p.name for p in base.TARGET.iterdir()} == {'targets.npy', 'targets.json'},
            'Invalid fitting-only consensus inventory')
    data = np.load(check(base.TARGET/'targets.npy', target['file']), mmap_mode='r', allow_pickle=False)
    require(data.shape == (len(net.train_ids), size**2, 4) and data.dtype == np.float32,
            'Unexpected world-normal target layout')
    K = net.train_imgs_info['Ks']
    stats = receipt['orientation'] = dict(steps=0, rays=0, target_rays=0, eligible=0,
                                         eligible_weight=0., target_manifest=item(path))
    net.render_core = MethodType(base.render_binding(renderer.NeROShapeRenderer.render_core, torch), net)
    original = net.train_step

    def guided(step):
        if base.weight(step) == 0:
            return original(step)
        start = net.train_batch_i
        batch = slice(start, start+net.cfg['train_ray_num'])
        camera = net.train_batch['idxs'][batch, 0]
        dirs = net.train_batch['dirs'][batch]
        pixel = base.pixels(torch, dirs, camera, K)
        selected = data[camera.numpy(), pixel.numpy()]
        raw = torch.from_numpy(selected).cuda()
        output = original(step)
        vector, mass = output.pop('orientation_moment')
        loss, eligible = angular(torch, vector, mass, raw[:, :3], raw[:, 3])
        output['orientation_loss'] = loss
        target_rays = int(np.count_nonzero(selected[:, 3]))
        count = int(eligible.sum())
        eligible_weight = float((eligible*raw[:, 3]).sum())
        stats['steps'] += 1
        stats['rays'] += len(raw)
        stats['target_rays'] += target_rays
        stats['eligible'] += count
        stats['eligible_weight'] += eligible_weight
        if (step-base.START) % base.PROBE_EVERY == 0 or step == base.END-1:
            with (out/'orientation.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=step, weight=base.weight(step), target_rays=target_rays,
                    eligible=count, eligible_weight=eligible_weight, loss=float(loss.detach()),
                    mean_inner_mass=float(mass.mean())), allow_nan=False)+'\n')
        return output

    net.train_step = guided

    def objective(outputs, dataset, step):
        return {'loss_orientation': base.weight(step)*outputs['orientation_loss']} if base.weight(step)>0 else {}

    trainer.train_losses = [*trainer.train_losses, objective]


def generated():
    with patch.object(base, 'install', install):
        return base.generated()


def train(f, args, out, receipt, torch, budget, progress, original):
    with patch.object(base, 'install', install):
        base.train(f, args, out, receipt, torch, budget, progress, original)
