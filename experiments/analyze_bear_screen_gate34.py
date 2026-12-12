"""Reuse the 300k analysis at the matched screening endpoint and audit state sidecars."""
import inspect

import numpy as np

from benchmarks.bell_nero_gate29 import check, read
from experiments import analyze_bear_full_endpoint_gate34 as full
from experiments import bear_screen_gate34_train as train
from experiments.bell_tensor_gate16_v2 import replace
from infrastructure.signatures import require


def read_sidecars(path,g):
    files=g['continuation']
    expected={'ray-order.npy','ray-shuffle-rng.npz','successor-witness.json',
              *(f'state-{s}{suffix}' for s in (train.ANCHOR,train.STOP) for suffix in ('.json','-rng.npz'))}
    require(files.keys()==expected,'Detached screen continuation inventory')
    for name,identity in files.items():
        check(path/name,identity)
    order=np.load(path/'ray-order.npy',mmap_mode='r',allow_pickle=False)
    require(order.dtype==np.int32 and order.shape==(train.POOL,) and order.min()==0 and order.max()==train.POOL-1
            and np.all(np.bincount(order,minlength=train.POOL)==1),'Invalid current ray permutation')
    with np.load(path/'ray-shuffle-rng.npz',allow_pickle=False) as z:
        require(z['before'].shape==z['after'].shape and z['before'].shape[0]==2
                and z['before'].dtype==z['after'].dtype==np.uint8,'Detached shuffle RNGs')
    rows={}
    for step in (train.ANCHOR,train.STOP):
        row=read(path/f'state-{step}.json')
        require(row['checkpoint']==g['retained_checkpoints'][str(step)] and row['next_iteration']==step
                and row['cursor']==train.cursor_at(step) and row['ray_pool']==train.POOL and row['loader_yielded']==step
                and row['ray_shuffle_count']==2 and row['ray_order']==files['ray-order.npy']
                and row['shuffle_rng']==files['ray-shuffle-rng.npz'] and row['scheduler']==g['scheduler']
                and row['rng']==files[f'state-{step}-rng.npz'],'Detached current training state')
        with np.load(path/f'state-{step}-rng.npz',allow_pickle=False) as z:
            require(set(z.files)=={'cpu','cuda','numpy','before_loader_cpu'}
                    and all(z[k].ndim==1 and len(z[k]) for k in z.files),'Invalid continuation RNG state')
        rows[str(step)]=row
    witness=read(path/'successor-witness.json')
    anchor=rows[str(train.ANCHOR)]
    require(witness['anchor']==anchor['checkpoint'] and anchor['successor']==files['successor-witness.json']
            and rows[str(train.STOP)]['successor'] is None
            and witness['native'] in g['training_witnesses'] and witness['native']['completed']==train.ANCHOR+1
            and witness['next_cursor']==train.cursor_at(train.ANCHOR+1),'Detached bounded successor')
    return rows


def checked_arm(f,args,batch,arm):
    source=replace(inspect.getsource(full.checked_arm),(
        ('==300000','==STOP'),('==300 and','==STOP//1000 and'),
        ("['300000']","[str(STOP)]"),
        ('compare_prefix(short,','compare_prefix(comparable_receipt(short),'),
    ))
    ns=dict(vars(full),STOP=train.STOP,G_KEEP=train.KEEP,comparable_receipt=train.comparable_receipt)
    exec(compile(source,'gate34-screen-receipts','exec'),ns)
    result=ns['checked_arm'](f,args,batch,arm)
    read_sidecars(result[0],result[1])
    return result


def validation_rows(path):
    source=replace(inspect.getsource(full.validation_rows),(('len(rows)==300','len(rows)==150'),))
    ns=dict(vars(full))
    exec(compile(source,'gate34-screen-validation-trajectory','exec'),ns)
    return ns['validation_rows'](path)


def verify(f,args,batch):
    source=replace(inspect.getsource(full.verify),(
        ("'mask_trajectory':item(train/'mask-components.jsonl')}",
         "'mask_trajectory':item(train/'mask-components.jsonl'),'continuation':g['continuation']}"),
        ("proof['gate31_initial_mask_contrast']", "proof['gate31_context']"),
        ("interpretation='early mask contrast conditional on matched settings and deterministic source-bound replay'",
         "A_completed_updates=150000,Gate31_completed_updates=300000,"
         "interpretation='Gate 31 is contextual because the endpoint budgets differ'"),
        ("dict(arms=proof,held=held", "dict(screening_endpoint=150000,context_endpoint=300000,arms=proof,held=held"),
    ))
    ns=dict(vars(full),checked_arm=checked_arm,validation_rows=validation_rows)
    exec(compile(source,'gate34-screen-analysis','exec'),ns)
    return ns['verify'](f,args,batch)
