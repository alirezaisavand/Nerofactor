"""Bindings to the pinned Sphere trainer and a resumable 50k boundary."""
import json
import random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks import sphere_native_pilot as pilot
from experiments import sphere_nero as sphere
from infrastructure.signatures import require


class PilotComplete(Exception):
    """Terminate before fetching update 50001 from the original training loop."""


def assets(f, folder):
    from scientific_variants.sphere_native_learned_v2 import read_assets

    return read_assets({key: dict(path=str(folder/(key+'.npz')), sha256=value['sha256'])
                        for key, value in f['assets'].items()})


def optimizer_check(trainer, report):
    shader = trainer.network.color_network
    ids = [id(p) for group in trainer.optimizer.param_groups for p in group['params']]
    active = [shader.tensor, shader.tensor_bias, *shader.outer_light.parameters(),
              *shader.inner_light.parameters(), *shader.albedo_predictor.parameters(),
              *shader.metallic_predictor.parameters()]
    require(all(p.requires_grad and ids.count(id(p))==1 for p in active)
            and all(not p.requires_grad for p in shader.physical.parameters()),
            'V2 optimizer inclusion or frozen encoder differs')
    report['optimizer_appearance'] = dict(active=len(active), frozen=sum(
        p.numel() for p in shader.physical.parameters()))


def capture_state(trainer, out, report, torch, step, best, iterator):
    n = trainer.network
    loader = trainer.train_set
    require(n.train_batch_i==step*512 and loader.generator is None
            and type(loader.dataset).__name__=='DummyDataset' and loader.dataset[0]=={}
            and iterator._num_yielded==step,
            'Unexpected ray/loader continuation state')
    np_rng = np.random.get_state()
    rng = dict(cpu=torch.get_rng_state().numpy(), cuda=torch.cuda.get_rng_state().numpy(),
               numpy_keys=np_rng[1])
    np.savez(out/'continuation-rng.npz', **rng)
    state = dict(next_iteration=step, best_validation=float(best), ray_cursor=n.train_batch_i,
                 ray_order=pilot.gate.item(out/'composed-ray-order-1.npy'),
                 python_rng=random.getstate(), numpy_rng=dict(generator=np_rng[0], offset=np_rng[2],
                         gaussian_pending=np_rng[3], gaussian=np_rng[4]),
                 rng=pilot.gate.item(out/'continuation-rng.npz'), scheduler=dict(vars(trainer.lr_manager)),
                 optimizer_lr=[group['lr'] for group in trainer.optimizer.param_groups],
                 checkpoint=report['endpoint_checkpoint'],
                 loader=dict(workers=loader.num_workers, consumed=step,
                             length=len(loader.dataset), generator='default CPU',
                             base_seed=int(iterator._base_seed), delivered=int(iterator._rcvd_idx),
                             dispatched=int(iterator._send_idx), worker_alive=list(iterator._workers_status),
                             batches='constant empty dictionaries; parent injects absolute iteration'),
                 renderer=dict(training=n.training, config=n.cfg, name=type(n).__name__))
    pilot.gate.write(out/'continuation.json', state)
    report['continuation'] = pilot.gate.item(out/'continuation.json')


def generated_training():
    """Reuse the actual source-bound Sphere trainer at its stop and checkpoint sites."""
    binder = sphere.parent.bind_method

    def bind(fn, changes, **namespace):
        if fn is sphere.parent.run:
            changes = [(old, new.replace("==f['scalar_ide_features']==72", "==f['appearance_features']==144"))
                       for old, new in changes]
            changes.extend([
                ("if not best and step==g.STEP:", "if not best and step==f['endpoint']:"),
                ("r['endpoint_relative']=path.relative_to(out).as_posix()",
                 "r['endpoint_relative']=path.relative_to(out).as_posix()\n"
                 "                capture_state(self,out,r,torch,step,best_para,owned.get('train_iter'))"),
                ("        r0=trainer.lr_manager", "        optimizer_check(trainer,r)\n        r0=trainer.lr_manager"),
                ("                step=local['step']\n", "                step=local['step']\n"
                 "                if step==f['endpoint']:\n"
                 "                    raise PilotComplete\n"),
                ('            trainer.run()', '            try:\n                trainer.run()\n'
                 '            except PilotComplete:\n                pass'),
                ("r['adam_returns']==g.STEP and r['validation_calls']==60 and r['periodic_saves']==300",
                 "r['adam_returns']==f['endpoint'] and r['validation_calls']==caps['validation_calls'] "
                 "and r['periodic_saves']==caps['periodic_saves']"),
            ])
            namespace['g'] = SimpleNamespace(**{**vars(namespace['g']), 'KEEP': (1000,)})
            namespace['configuration'] = lambda cfg, arm, seed: configure(cfg, arm, seed)
            namespace.update(PilotComplete=PilotComplete,capture_state=capture_state,optimizer_check=optimizer_check)
        return binder(fn, changes, **namespace)

    with patch.object(sphere.parent, 'bind_method', bind):
        return sphere.trainer()


def configure(cfg, arm, seed):
    sphere.configuration(cfg, 'N-A', seed)
    cfg['name'] = 'sphere_'+arm
    return cfg


def train(f, args, out, report, torch, budget, progress, original):
    from network import field, renderer
    from scientific_variants.sphere_native_learned_v2 import bind

    with bind(field, renderer, eta=f['arms'][args.arm]['eta'], assets=assets(f, pilot.NATIVE_ASSETS),
              implementation=f.get('implementation','reference')):
        generated_training()(f, args, out, report, torch, budget, progress, original)
