"""Pristine NeRO loop with a separately witnessed restoration boundary."""
import hashlib
import json
from pathlib import Path
import random
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import contextmanager

import numpy as np

from benchmarks import sphere_native_continuation as p
from experiments import sphere_nero as sphere
from experiments import sphere_nero_observation as observation
from experiments.sphere_native_pilot_train import assets, configure, optimizer_check
from infrastructure.g_checkpoint import optimizer_preflight, strict_network_load
from infrastructure.signatures import require
from scientific_variants.sphere_native_learned_v2 import bind

g=p.g
PARENT=Path('/inputs/parent')


class ReplayComplete(Exception):
    pass


def digest_tensor(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy()).hexdigest()


def tuple_tree(value):
    return tuple(map(tuple_tree,value)) if isinstance(value,list) else value


def rng_state(torch):
    return [digest_tensor(torch.get_rng_state()),digest_tensor(torch.cuda.get_rng_state())]


def restore_rng(torch,source,state,item):
    with np.load(g.check(source/'continuation-rng.npz',item),allow_pickle=False) as z:
        torch.set_rng_state(torch.from_numpy(z['cpu']))
        torch.cuda.set_rng_state(torch.from_numpy(z['cuda']))
        n=state['numpy_rng']
        np.random.set_state((n['generator'],z['numpy_keys'],n['offset'],n['gaussian_pending'],n['gaussian']))
        require(rng_state(torch)==[hashlib.sha256(z[k]).hexdigest() for k in ('cpu','cuda')],
                'Restored Torch RNG state differs')
    random.setstate(tuple_tree(state['python_rng']))


def optimizer_hash(state):
    values={str(k):{n:digest_tensor(v) if hasattr(v,'detach') else v for n,v in x.items()}
            for k,x in state['state'].items()}
    return hashlib.sha256(json.dumps([state['param_groups'],values],sort_keys=True).encode()).hexdigest()


class SuffixLedger(observation.RayLedger):
    def __init__(self,out,stream,torch,caps):
        super().__init__(out,stream,torch,caps)
        self.steps=p.START
        self.initial=True

    def permutation(self,indices):
        if self.initial:
            expected=np.load(PARENT/'composed-ray-order-1.npy',mmap_mode='r',allow_pickle=False)
            source=indices.numpy()
            require(expected.shape==source.shape and np.array_equal(expected,source),
                    'Reconstructed initial data permutation differs from saved order')
            self.order=expected
            self.initial=False
        else:
            super().permutation(indices)

    def sample(self,start,count,step):
        if step==p.START:
            self.last=dict(cursor=start,ray=hashlib.sha256(self.order[start:start+count]).hexdigest(),
                           rng=rng_state(self.torch))
        # Preserve the original absolute update in its ledger checks.
        super().sample(start,count,step)


@contextmanager
def observe(renderer,native_loss,out,torch,caps,report):
    ledgers=[]
    def create(*args):
        ledger=SuffixLedger(*args)
        ledgers.append(ledger)
        return ledger
    with patch.object(observation,'RayLedger',create),observation.observe(renderer,native_loss,out,torch,caps,report):
        yield ledgers[0]


def make_training(parent, arm, replay, expected):
    binder=sphere.parent.bind_method
    adapter=parent['files']
    def load(trainer,torch,r,owned):
        side=g.read(g.check(PARENT/'continuation.json',adapter['continuation.json']))
        path=g.check(PARENT/parent['checkpoint'],adapter[parent['checkpoint']])
        require(side['next_iteration']==p.START and side['checkpoint']==adapter[parent['checkpoint']]
                and side['scheduler']==vars(trainer.lr_manager)
                and trainer.train_set.generator is None and trainer.train_set.dataset[0]=={}
                and type(trainer.train_set.dataset).__name__=='DummyDataset'
                and side['loader']['consumed']==p.START and len(trainer.train_set.dataset)==side['loader']['length'],
                'Checkpoint loader or schedule differs')
        r['checkpoint_window']=str(path)
        try:
            from infrastructure.g_checkpoint import load_checked
            saved=load_checked(path,side['checkpoint']['sha256'],torch,trusted=True)
        finally:
            del r['checkpoint_window']
        require(set(saved)=={'step','best_para','network_state_dict','optimizer_state_dict'}
                and saved['step']==p.START and float(saved['best_para'])==side['best_validation'],
                '50k checkpoint envelope differs')
        strict_network_load(trainer.network,saved['network_state_dict'],torch)
        receipt=g.read(g.check(PARENT/'training.json',adapter['training.json']))
        state=sphere.parent.state_sha(trainer.network.state_dict())
        require(state==receipt['endpoint_network_sha256'],'Restored network differs from parent')
        opt=saved['optimizer_state_dict']
        optimizer_preflight(trainer.optimizer,opt,trainer.network,torch)
        fingerprint=optimizer_hash(opt)
        trainer.optimizer.load_state_dict(opt)
        require(fingerprint==optimizer_hash(trainer.optimizer.state_dict())
                and [v['lr'] for v in trainer.optimizer.param_groups]==side['optimizer_lr'],
                'Restored Adam state differs')
        trainer.network.train_batch_i=side['ray_cursor']
        require(side['ray_cursor']==512*p.START,'Detached ray cursor')
        r['restored']=dict(parent_checkpoint=side['checkpoint'],model=state,adam=fingerprint,
                           cursor=side['ray_cursor'],scheduler=side['scheduler'])
        owned['side']=side
        return side['best_validation'],p.START

    def successor(trainer,local,r,torch,ledger,owned):
        side=owned['side']
        from math import cos,pi
        clock=side['scheduler']
        fraction=(p.START-clock['warm_up_end'])/(clock['end_iter']-clock['warm_up_end'])
        wanted=clock['learning_rate']*(clock['learning_rate_alpha']+
            (1-clock['learning_rate_alpha'])*(1+cos(pi*fraction))/2)
        require(ledger.last['cursor']==side['ray_cursor'] and local['step']==p.START
                and abs(float(local['lr'])-wanted)<1e-12,'Absolute successor cursor or scheduler differs')
        # No worker IDs, durations or allocation metrics enter this witness.
        actual=dict(pre=r['restored'],batch=ledger.last,lr=float(local['lr']),
                    losses={k:float(x.detach().mean().item()) for k,x in local['log_info'].items() if k.startswith('loss')},
                    model=sphere.parent.state_sha(trainer.network.state_dict()),
                    adam=optimizer_hash(trainer.optimizer.state_dict()),after_rng=rng_state(torch),
                    after_cursor=trainer.network.train_batch_i)
        require(actual['after_cursor']==side['ray_cursor']+512,'Successor cursor drift')
        r['successor']=actual
        if not replay:
            require(actual==expected,'Continuation disagrees with both successor replays')

    def generate(fn,changes,**ns):
        if fn is not sphere.parent.run:
            return binder(fn,changes,**ns)
        changes=[(a,b.replace("==f['scalar_ide_features']==72","==f['appearance_features']==144")
) for a,b in changes]
        changes.extend([
          ("r.update(adam_returns=0","r.update(adam_returns=START"),
          ('    class Trainer(native.Trainer):','    owned={}\n    class Trainer(native.Trainer):'),
          ('return super()._load_model()', 'return restore(self,torch,r,owned)'),
          ('    owned={}\n    before=None','    before=None'),
          ("if not best and step==g.STEP:", "if not best and step==300000:"),
          ("require(k==r['adam_returns']==(r['validation_calls']+1)*5000",
           "require(k==r['adam_returns']==START+(r['validation_calls']+1)*5000"),
          ("r['adam_returns']<g.STEP and local['start_step']==0",
           "r['adam_returns']<=g.STEP and local['start_step']==START"),
          ("                if step==1000:", """                if step==START:
                    require(owned['train_iter']._num_yielded==0,'Fresh dummy-loader cursor differs')
                    restore_rng(torch,PARENT,owned['side'],parent_items['continuation-rng.npz'])
                    signal.setitimer(signal.ITIMER_REAL,0)
                if replay and step==START+1:
                    raise ReplayComplete
                if step==1000:"""),
          ("                if k in probes:", """                if k==START+1:
                    successor(trainer,local,r,torch,ledger,owned)
                    progress()
                if k in probes:"""),
          ("            trainer.run()", """            try:
                trainer.run()
            except ReplayComplete:
                pass"""),
          ("and r['adam_returns']==g.STEP and r['validation_calls']==60 and r['periodic_saves']==300",
           "and r['adam_returns']==f['stop'] and r['validation_calls']==caps['validation_calls'] "
           "and r['periodic_saves']==caps['periodic_saves']"),
          ("    r['validation_workers']=loader_count(out,'validation')",
           "    r['validation_workers']=[] if replay else loader_count(out,'validation')"),
        ])
        # Intercept the observer binding already inserted by sphere.trainer.
        changes=[(a,b.replace(",out,torch,caps,r), adapter.bind_acquisition",",out,torch,caps,r) as ledger, adapter.bind_acquisition"))
                 for a,b in changes]
        ns['g']=SimpleNamespace(**{**vars(ns['g']),'KEEP':() if replay else (150000,)})
        ns.update(configuration=configure,observe=observe,restore=load,successor=successor,START=p.START,
                  replay=replay,ReplayComplete=ReplayComplete,restore_rng=restore_rng,PARENT=PARENT,parent_items=adapter)
        return binder(fn,changes,**ns)
    with patch.object(sphere.parent,'bind_method',generate):
        return sphere.trainer()


def run(f,args,out,r,torch,budget,progress,original):
    from network import field,renderer

    arm=args.arm
    replay=args.phase.startswith('replay-')
    work=dict(f['work'])
    work['updates']=f['endpoint']
    if replay:
        work.update(updates=p.START+1,validation_calls=0,periodic_saves=0,best_saves=0,shuffle_permutations=0,
                    train_rays=512,train_sample_slots=512*160,validation_rays=0,validation_sample_slots=0)
    expected=None if replay else g.read(Path('/inputs/successor.json'))[arm]
    r['implementation']=f['implementation']
    observed=[]
    r['occurrence_rng']=observed
    def permutation(n,step):
        if len(observed)>=f['replay']['cpu_gpu_rng_observations']:
            return torch.randperm(n,device='cuda')
        before=rng_state(torch)
        value=torch.randperm(n,device='cuda')
        observed.append(dict(iteration=step,population=n,before=before,after=rng_state(torch)))
        return value
    measure=sphere.parent.bind_method(renderer.NeROShapeRenderer.compute_occ_loss,[
        ("torch.randperm(indices.shape[0], device='cuda')","permutation(indices.shape[0],step)")],
        permutation=permutation)
    with patch.object(renderer.NeROShapeRenderer,'compute_occ_loss',measure),bind(
            field,renderer,eta=f['arms'][arm]['eta'],assets=assets(f,p.pilot.NATIVE_ASSETS),
            implementation=f['implementation']):
        make_training(f['parents'][arm],arm,replay,expected)(
            dict(f,work=work,stop=p.START+1 if replay else f['endpoint']),args,out,r,torch,budget,progress,original)
