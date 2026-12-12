"""Shorten the Gate 34 stop boundary while preserving native scheduling and state."""
from contextlib import contextmanager
import random
from unittest.mock import patch

import numpy as np

from benchmarks.bell_nero_gate29 import check, item, write
from experiments import bear_full_endpoint_gate34_train as full
from experiments.bell_tensor_gate16_v2 import replace
from infrastructure.signatures import require

STOP=150000
HORIZON=300000
ANCHOR=149000
KEEP=(1000,15000,30000,50000,ANCHOR,STOP)
POOL=86*1024*768
RAYS=512
FIRST_WRAP=POOL//RAYS-1
STATE_WORK=dict(shuffle_calls=2,permutation_indices=POOL,sidecar_boundaries=[ANCHOR,STOP],
                successor_native_witness=ANCHOR+1)


def geometry_train():
    return replace(full.geometry_train(), (
        ('t.lr_manager.end_iter==g.STEP', 't.lr_manager.end_iter==HORIZON'),
        ("'depth':300", "'depth':g.LIMITS['validation_calls']"),
        ("            with (out/'checkpoint-events.jsonl').open('a') as stream:",
         """            if not best and step in (ANCHOR,g.STEP):
                state.capture(t,owned['train_iter'],step,item)
            with (out/'checkpoint-events.jsonl').open('a') as stream:"""),
        ('100000,200000,g.STEP}', '100000,ANCHOR+1,g.STEP}'),
        ("                report['training_witnesses'].append(row)",
         """                if k==ANCHOR+1:
                    state.successor(t,row)
                report['training_witnesses'].append(row)"""),
        ("            t.run()\n", "            t.run()\n            state.seal(t)\n"),
    ))


def native_binding():
    return replace(full.native_binding(), (
        ('cfg=dict(cfg,SDF_loss_weight=3)','cfg=dict(cfg,SDF_loss_weight=3,total_step=STOP)'),
        ('best_saves_max=300,periodic_saves=300,validation_calls=300',
         'best_saves_max=150,periodic_saves=150,validation_calls=150'),
        ('        derivative=stack.enter_context(select(renderer,mask_observer))',
         """        derivative=stack.enter_context(select(renderer,mask_observer))
        stack.enter_context(state.observe_transport(torch,derivative))"""),
        ('FG_WITNESS=texture_witness,monitor=monitor,',
         'FG_WITNESS=texture_witness,monitor=monitor,state=state,HORIZON=HORIZON,ANCHOR=ANCHOR,'),
    ))


def comparable_receipt(r):
    """Project only the stop-length field for replay against a Gate 34 prefix."""
    require(r['scheduler']['end_iter']==HORIZON,'Screening scheduler horizon changed')
    result=dict(r)
    for key in ('effective_trainer','effective_renderer'):
        require(r[key]['total_step']==STOP,'Screening stop length changed')
        result[key]=dict(r[key],total_step=HORIZON)
    return result


def cursor_at(step):
    return (step-FIRST_WRAP)*RAYS


def compose_order(torch,before,after,n):
    """Reproduce the pinned CPU randperm calls without advancing the parent RNG."""
    generator=torch.Generator(device='cpu')
    require(len(before)==len(after)==2,'Unexpected shuffle count')
    result=None
    for start,end in zip(before,after):
        generator.set_state(start)
        take=torch.randperm(n,generator=generator,device='cpu')
        require(generator.get_state().equal(end),'Shuffle generator draw differs')
        result=take if result is None else result[take]
    return result.to(dtype=torch.int32).numpy()


class Capture:
    def __init__(self,out,report):
        self.out,self.report=out,report
        self.before,self.after=[],[]
        self.loader_cpu=None
        self.records={}

    @contextmanager
    def observe_transport(self,torch,derivative):
        shuffle=derivative._shuffle_train_batch
        iterate=torch.utils.data.DataLoader.__iter__

        def watched_shuffle(renderer):
            require(len(self.before)<2,'More than two native ray permutations')
            self.before.append(torch.get_rng_state().clone())
            shuffle(renderer)
            self.after.append(torch.get_rng_state().clone())

        def watched_loader(loader):
            if loader.dataset.is_train:
                require(self.loader_cpu is None,'Training dummy loader restarted')
                self.loader_cpu=torch.get_rng_state().clone()
            return iterate(loader)

        self.torch=torch
        with patch.object(derivative,'_shuffle_train_batch',watched_shuffle), \
             patch.object(torch.utils.data.DataLoader,'__iter__',watched_loader):
            yield

    def capture(self,t,loader,step,checkpoint):
        from experiments.bell_geometry_gate10_train_v1 import state_sha

        net=t.network
        torch=self.torch
        require(net.tbn==POOL and net.train_batch_i==cursor_at(step)
                and int(loader._num_yielded)==step and self.loader_cpu is not None
                and len(self.before)==len(self.after)==2 and step not in self.records,
                'Unexpected continuation boundary')
        start=net.train_batch_i
        cpu=torch.get_rng_state()
        cuda=torch.cuda.get_rng_state_all()
        require(len(cuda)==1,'Unexpected continuation CUDA stream inventory')
        npr=np.random.get_state()
        arrays=self.out/f'state-{step}-rng.npz'
        np.savez_compressed(arrays,cpu=cpu.numpy(),cuda=cuda[0].cpu().numpy(),numpy=npr[1],
                            before_loader_cpu=self.loader_cpu.numpy())
        self.records[step]=dict(checkpoint=checkpoint, next_iteration=step, cursor=start, ray_pool=net.tbn,
            ray_shuffle_count=len(self.before), next_ray_sha256=state_sha({k:v[start:start+RAYS] for k,v in net.train_batch.items()}),
            train_pose_sha256=state_sha({'poses':net.train_poses}),loader_yielded=int(loader._num_yielded),
            loader_base_seed=int(loader._base_seed), loader_sampler=type(loader._index_sampler).__name__,
            numpy=[npr[0],*npr[2:]],python=random.getstate(),scheduler=dict(vars(t.lr_manager)),
            default_dtype=str(torch.get_default_dtype()),default_device=str(torch.tensor(0.).device),
            renderer_state=dict(module_modes={k:m.training for k,m in net.named_modules()},
                                renderer_cfg=net.cfg,tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32),
                                tf32_cudnn=bool(torch.backends.cudnn.allow_tf32)),
            rng=item(arrays))

    def successor(self,t,row):
        from experiments.bell_geometry_gate10_train_v1 import state_sha
        from experiments.bear_initialization_gate32_train import rng_digest

        require(ANCHOR in self.records and row['completed']==ANCHOR+1,'Detached successor witness')
        adam=t.optimizer.state_dict()
        hashes={}
        for i,values in adam['state'].items():
            hashes[str(i)]=dict(tensors=state_sha({k:v for k,v in values.items() if self.torch.is_tensor(v)}),
                                step=int(values['step']))
        write(self.out/'successor-witness.json',dict(anchor=self.records[ANCHOR]['checkpoint'],native=row,
             model_sha256=state_sha(t.network.state_dict()),optimizer_groups=adam['param_groups'],optimizer_state=hashes,
             next_cursor=t.network.train_batch_i,cpu_rng_sha256=rng_digest(self.torch.get_rng_state()),
             cuda_rng_sha256=rng_digest(self.torch.cuda.get_rng_state())))

    def seal(self,t):
        torch=self.torch
        require(set(self.records)=={ANCHOR,STOP},'Missing continuation boundaries')
        cpu=torch.get_rng_state()
        order=self.out/'ray-order.npy'
        np.save(order,compose_order(torch,self.before,self.after,t.network.tbn),allow_pickle=False)
        require(torch.get_rng_state().equal(cpu),'Permutation capture advanced the training RNG')
        streams=self.out/'ray-shuffle-rng.npz'
        np.savez_compressed(streams,before=np.stack([x.numpy() for x in self.before]),
                            after=np.stack([x.numpy() for x in self.after]))
        successor=item(self.out/'successor-witness.json')
        for step,record in self.records.items():
            write(self.out/f'state-{step}.json',dict(record,ray_order=item(order),shuffle_rng=item(streams),
                                                   successor=successor if step==ANCHOR else None))
        self.report['continuation']={name:item(self.out/name) for name in (
            'ray-order.npy','ray-shuffle-rng.npz','successor-witness.json',
            *(f'state-{s}{suffix}' for s in (ANCHOR,STOP) for suffix in ('.json','-rng.npz')))}


def run_geometry(out,source,plan,report,torch,cfg,budget,progress):
    def admit_prefix(path,r,reference,t,original):
        projected=comparable_receipt(r)
        full.admit_prefix(path,projected,reference,t,original)
        r['prefix_gate']=projected['prefix_gate']

    # Bind only the historical adapter's execution-length parameters and sidecars.
    namespace=dict(vars(full.parent))
    namespace.update(G_UPDATES=STOP,G_KEEP=KEEP,geometry_train=geometry_train,prefix=full.prefix,
                     continuous=full.continuous,LegacyObserver=full.LegacyObserver,patch=patch,selected=full.selected,
                     admit_prefix=admit_prefix,STOP=STOP,ANCHOR=ANCHOR,HORIZON=HORIZON,state=Capture(out,report))
    limits=plan['prefix_work']
    report['prefix_work']=dict.fromkeys(limits,0)
    def charge(key,amount):
        used=report['prefix_work'][key]
        require(0<=amount<=limits[key]-used,'Screening prefix work cap: '+key)
        report['prefix_work'][key]+=amount
    namespace['charge']=charge
    exec(compile(native_binding(),'gate34-screen-native-binding','exec'),namespace)
    namespace['run_geometry'](out,source,plan,report,torch,cfg,budget,progress)
    require(report['prefix_gate']['passed'] and report['prefix_work']==limits and report['stability_rows']==1000
            and report['paired_v2_reverse_sweeps']==0 and report['continuation'],'Incomplete screening training')
    report['stability_ledger']=item(out/full.legacy.LEDGER)
