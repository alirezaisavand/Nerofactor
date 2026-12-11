"""Source/metadata conventions for exact continuation of Bear V3's Ambient trajectory."""
from hashlib import sha256
import inspect
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from benchmarks.bell_nero_gate29 import check, item, read, write
from experiments.bear_gate31_adapters import material_train
from infrastructure.g_checkpoint import group_settings, optimizer_preflight, strict_network_load
from infrastructure.signatures import require

POOL = 12_642_236
BATCH = 512
SEED = 6033
FIRST = 10_000
END = 100_000
ENDPOINTS = (20_000, 40_000, 60_000, 80_000, 100_000)
REPLAY = (8000, 8002)
VALIDATION = 10_508
SHADOW_SAMPLES = 1536
BASE_TRAINER_SHA = 'c5268e940b87043dd72c08fd3952757435d49bcf22ec66dc386ae21e327ed23d'
ORIGINAL_BATCH = Path('/home/isavand/paper/evidence/bear-practical-material-gate31-v3-833640e34aab4a74bbe38cffdc097a01')
FROZEN_INPUTS = ('protocol','variant','arm','benchmark_sha256','freeze_sha256','completed_updates')
STATE_FIELDS = ('network_state_dict','optimizer_state_dict','torch_RNG','CUDA_RNG',
                'sample_RNG','sample_order','sample_cursor')


def workload(first, end, endpoints):
    draws = 8*len(endpoints)
    updates = end-first
    probes = end//2000-first//2000
    return dict(optimizer_updates=updates, fitting_observations=BATCH*updates,
                shader_calls=updates+draws*((VALIDATION+BATCH-1)//BATCH),
                shadow_rays=(BATCH*updates+draws*VALIDATION)*SHADOW_SAMPLES,
                component_reverse_sweeps=5*probes,tensor_admission_predictor_calls=0,
                tensor_admission_reverse_sweeps=0)


def index_stream(size, first, end, *, seed=SEED, batch=BATCH):
    """The original RandomState shuffles the complete ordered inventory once per epoch."""
    require(batch<=size<2**32 and 0<=first<=end,'Invalid continuation stream bounds')
    rng = np.random.RandomState(seed)
    per_epoch = size//batch
    for offset in range(0,end,per_epoch):
        order = rng.permutation(size)
        lower=max(0,first-offset)
        upper=min(end-offset,per_epoch)
        for i in range(lower,upper):
            yield order[i*batch:(i+1)*batch]


def stream_hash(size, first, end, *, seed=SEED, batch=BATCH):
    digest=sha256()
    for row in index_stream(size,first,end,seed=seed,batch=batch):
        digest.update(row.astype('<u4',copy=False).tobytes())
    return digest.hexdigest()


def expected_saved_sampler(size, completed, *, seed=SEED, batch=BATCH):
    # At an exact epoch boundary the next permutation has not been drawn yet.
    require(completed>0 and size>=batch,'Empty checkpoint sampler')
    rng=np.random.RandomState(seed)
    epoch, within=divmod(completed-1,size//batch)
    for _ in range(epoch+1):
        order=rng.permutation(size)
    return rng.get_state(),order,(within+1)*batch


def rng_identity(tensor):
    return sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()


def restore_payload(payload, expected, model, optimizer, sample_rng, torch, *,
                    sample_count=POOL, expected_rng=None, previous_lr=None):
    """Restore an already-admitted in-memory payload. No file I/O or deserialization."""
    require(set(payload)==set(FROZEN_INPUTS+STATE_FIELDS) and set(expected)==set(FROZEN_INPUTS)
            and all(payload[k]==v for k,v in expected.items()),'Foreign material checkpoint payload')
    completed=expected['completed_updates']
    require(not optimizer.state,'Continuation needs freshly constructed Adam with original parameter order')
    saved=payload['optimizer_state_dict']
    optimizer_preflight(optimizer,saved,model,torch)
    expected_groups=group_settings(optimizer.param_groups)
    old_groups=group_settings(saved['param_groups'])
    require(len(expected_groups)==1 and all({k:v for k,v in a.items() if k!='lr'}==
                   {k:v for k,v in b.items() if k!='lr'} for a,b in zip(expected_groups,old_groups)),
            'Saved Adam group policy differs from original AMSGrad recipe')
    if previous_lr is not None:
        require(all(g['lr']==previous_lr for g in saved['param_groups']), 'Checkpoint LR disagrees with birth step')
    for live, old in zip(optimizer.param_groups,saved['param_groups']):
        for parameter,key in zip(live['params'],old['params']):
            state=saved['state'].get(key)
            require(state is None or (parameter.requires_grad and int(state['step'])==completed),
                    'Unexpected per-parameter Adam step or trainable group')
    reference_rng, reference_order, cursor=expected_saved_sampler(sample_count,completed)
    sample=payload['sample_RNG']
    order=payload['sample_order']
    require(type(order) is np.ndarray and order.dtype==reference_order.dtype
            and np.array_equal(order,reference_order) and payload['sample_cursor']==cursor
            and sample[0]==reference_rng[0] and np.array_equal(sample[1],reference_rng[1])
            and sample[2:]==reference_rng[2:],'Saved fitting cursor, permutation or MT state differs')
    torch_rng=payload['torch_RNG']
    cuda_rng=payload['CUDA_RNG']
    require(torch.is_tensor(torch_rng) and torch_rng.device.type=='cpu' and torch_rng.dtype==torch.uint8
            and torch_rng.ndim==1,'Invalid saved CPU generator state')
    require(type(cuda_rng) is list and len(cuda_rng)==1 and torch.is_tensor(cuda_rng[0])
            and cuda_rng[0].device.type=='cpu' and cuda_rng[0].dtype==torch.uint8 and cuda_rng[0].ndim==1,
            'Invalid saved single-device material CUDA generator')
    if expected_rng is not None:
        require(rng_identity(cuda_rng[0])==expected_rng,'Saved CUDA state disagrees with frozen boundary ledger')
    strict_network_load(model,payload['network_state_dict'],torch)
    optimizer.load_state_dict(saved)
    require(group_settings(optimizer.param_groups)==old_groups,'Restored Adam group settings differ')
    for group,old in zip(optimizer.param_groups,saved['param_groups']):
        for parameter,key in zip(group['params'],old['params']):
            if key not in saved['state']:
                continue
            new,before=optimizer.state[parameter],saved['state'][key]
            require(int(new['step'])==int(before['step']) and all(
                new[k].device==parameter.device and torch.equal(new[k].detach().cpu(),before[k].detach().cpu())
                for k in set(before)-{'step'}),'Restored Adam moments differ')
    sample_rng.set_state(sample)
    torch.set_rng_state(torch_rng)
    torch.cuda.set_rng_state_all(cuda_rng)
    require(torch.equal(torch.get_rng_state(),torch_rng) and torch.equal(torch.cuda.get_rng_state(0),cuda_rng[0]),
            'Continuation RNG state differs immediately after installation')
    return order,cursor


def trainer_source():
    """Generate the restart boundary and cadence; the optimizer iteration body stays intact."""
    code=material_train()
    require(sha256(code.encode()).hexdigest()==BASE_TRAINER_SHA,'Detached Bear V3 generated trainer')
    begin=code.index('                if tensor_plan:\n                    sibling_attachment')
    end=code.index("                with storage.training_log(args.output/'training.jsonl') as log:",begin)
    code=code[:begin]+"""                # The verified parent already passed the normal initial gates.
                # Reconstruct and check the admitted model before installing the saved state.
                sibling=None
                order,cursor=acquisition.restore(shader,optimizer,sample_rng,torch,report)
"""+code[end:]
    for before,after in (
        ('        def evaluate(step):',
         '        def evaluate(step):\n            acquisition.charge_illumination(32768)'),
        ('with evaluation_scope(shader,torch,np),torch.no_grad()',
         'with evaluation_scope(shader,torch,np) as rng_witness,torch.no_grad()'),
        ("            shader.train();report['saved_endpoints'].append",
         "            require(rng_witness['RNG_and_modes_restored'],'Validation RNG restoration failed')\n"
         "            report.setdefault('validation_rng_restored',[]).append(step)\n"
         "            shader.train();report['saved_endpoints'].append"),
        ('                acquisition.sampling_complete()',
         '                acquisition.verify_training_rng(torch)\n                acquisition.sampling_complete()'),
        ('for step in range(10000):','for step in range(acquisition.first,acquisition.end):'),
        ('                        if (step+1)%2000==0:\n                            log.flush()',
         '                        if step+1 in acquisition.endpoints:\n                            log.flush()'),
        ("                require(report['optimizer_returns']==10000,'Incomplete recovery history')",
         """                require(report['optimizer_returns']==acquisition.end-acquisition.first,
                        'Incomplete material suffix')"""),
    ):
        require(code.count(before)==1,'Original material continuation hook differs')
        code=code.replace(before,after)
    return code


def suffix_sampling_class(first, end, *, hash_steps=()):
    """An absolute-step overlay of the admitted uniform and Gaussian observers."""
    from infrastructure.bell_material_pair_gate13 import SamplingAudit
    from experiments.train_bell_tensor_gate16 import TensorSamplingAudit

    source=inspect.getsource(SamplingAudit)
    for before,after in (
        ('self.steps=0','self.steps=first_step'),
        ('step==self.steps<10000','step==self.steps<end_step'),
        ('self.steps==10000','self.steps==end_step'),
        ('PROBES={0,1999,3999,5999,7999,9999}','PROBES=hash_steps'),
    ):
        require(source.count(before)==1, 'Detached original tensor tape observer')
        source=source.replace(before,after)
    ns=dict(SamplingAudit.step.__wrapped__.__globals__, first_step=first, end_step=end, hash_steps=frozenset(hash_steps))
    exec(compile(source,'bear-material-suffix-sampling','exec'),ns)
    tensor=inspect.getsource(TensorSamplingAudit)
    ns.update({k:v for k,v in TensorSamplingAudit.step.__wrapped__.__globals__.items() if k!='SamplingAudit'})
    exec(compile(tensor,'bear-material-suffix-gaussian-tape','exec'),ns)
    return ns['TensorSamplingAudit']


class SuffixPositions:
    """Record actual indices and refuse any divergence from the original global shuffle."""
    def __init__(self, values, output, first, end, *, batch=BATCH):
        self.values,self.first,self.end,self.batch = values,first,end,batch
        self.expected = index_stream(len(values),first,end,batch=batch)
        self.current=first
        self.path=Path(output)/'photometric-indices.u32le'
        self.path.touch(exist_ok=False)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, indices):
        require(self.current<self.end and np.array_equal(indices,next(self.expected,None)),
                'Actual material suffix diverges from the fixed index stream')
        with self.path.open('ab') as stream:
            stream.write(indices.astype('<u4',copy=False).tobytes())
        self.current+=1
        return self.values[indices]

    def verify(self, sha):
        require(self.current==self.end and self.path.stat().st_size==(self.end-self.first)*self.batch*4
                and next(self.expected,None) is None and item(self.path)['sha256']==sha,
                'Detached material suffix index ledger')


def replay_gate(expected, sampling, gaussian, rows):
    """Check the two archived steps before any 100k continuation is eligible."""
    require(sampling==expected['sampling'] and gaussian==expected['gaussian'],
            'Restored tape chronology or proposal settings differ from V3')
    # Timing counters are incidental. The archived scientific row schema is exact.
    clock_keys={'wall_seconds','elapsed_seconds','CUDA_seconds','observer_seconds'}
    wanted=[{k:v for k,v in row.items() if k not in clock_keys} for row in expected['scalar_rows']]
    rows=[{k:v for k,v in row.items() if k not in clock_keys} for row in rows]
    require(len(rows)==len(wanted)==REPLAY[1]-REPLAY[0], 'Wrong bounded replay length')
    def compare(old,new,path):
        if isinstance(old,dict):
            require(isinstance(new,dict) and set(old)==set(new),'Replay row key mismatch '+path)
            for key in old:
                compare(old[key],new[key],path+'.'+key)
        elif isinstance(old,list):
            require(isinstance(new,list) and len(old)==len(new),'Replay vector mismatch '+path)
            for i,(a,b) in enumerate(zip(old,new)):
                compare(a,b,path+f'[{i}]')
        elif type(old) is float:
            # Tight tolerance on reduction-order roundoff. RNG and IDs remain exact.
            require(type(new) in (float,int) and math.isfinite(new)
                    and math.isclose(old,new,rel_tol=2e-6,abs_tol=1e-8),'Replay numerical difference '+path)
        else:
            require(type(old)==type(new) and old==new,'Replay witness mismatch '+path)
    compare(wanted,rows,'training')


def archive_metadata(batch=ORIGINAL_BATCH):
    """Authenticate evidence by bytes and inspect ZIP directory names only."""
    verify=read(batch/'verification.json')
    parent=batch/'material/Final-Ambient-Joint'
    required=('checkpoint-08000.pth','checkpoint-10000.pth','sampling-tapes.jsonl','gaussian-tapes.jsonl',
              'training.jsonl','photometric-indices.u32le','recovery.json','initial.json')
    prefix=parent.relative_to(batch).as_posix()
    artifacts={k:verify['artifacts'][prefix+'/'+k] for k in required}
    for name,identity in artifacts.items():
        check(parent/name,identity)
    headers={}
    for name in ('checkpoint-08000.pth','checkpoint-10000.pth'):
        with zipfile.ZipFile(parent/name) as archive:
            entries=archive.infolist()
            headers[name]=dict(zip_directory_entries=len(entries),total_uncompressed_bytes=sum(z.file_size for z in entries),
                               pickle_member_name=[z.filename for z in entries if z.filename.endswith('/data.pkl')])
    with (parent/'sampling-tapes.jsonl').open() as stream:
        tapes=[json.loads(line) for line in stream]
    with (parent/'gaussian-tapes.jsonl').open() as stream:
        gaussian=[json.loads(line) for line in stream]
    with (parent/'training.jsonl').open() as stream:
        train=[json.loads(line) for line in stream]
    require([r['step'] for r in tapes]==[r['step'] for r in gaussian]==list(range(FIRST))
            and [r['completed_updates'] for r in train]==list(range(1,FIRST+1)), 'Original chronology differs')
    continuity=[t for t in range(1,FIRST) if tapes[t]['RNG_before']!=tapes[t-1]['RNG_after']]
    require(not continuity, 'Archived native sampling RNG chain has discontinuities')
    require(stream_hash(POOL,0,FIRST)==artifacts['photometric-indices.u32le']['sha256'],
            'Original observation stream cannot be reproduced')
    selected=read(parent/'recovery.json')
    held=read(batch/'held/receipt.json')
    return dict(original_batch=str(batch), parent_verifier=item(batch/'verification.json'),
                artifacts=artifacts, checkpoint_zip_directory_only=headers, sampling_chain_checked_pairs=FIRST-1,
                validation_boundary_checks=[dict(step=s,same=tapes[s]['RNG_before']==tapes[s-1]['RNG_after'])
                                            for s in range(2000,FIRST,2000)],
                replay_witnesses=dict(sampling=tapes[8000:8002],gaussian=gaussian[8000:8002],
                                      scalar_rows=train[8000:8002],checkpoint_cuda_sha256=tapes[7999]['RNG_after']),
                final_cuda_sha256=tapes[-1]['RNG_after'],
                saved_LR={str(s):train[s-1]['lr'] for s in (8000,FIRST)}, original_endpoints=selected['saved_endpoints'],
                checkpoint_protocol={str(s):dict(protocol=selected['protocol'],variant=selected['initial']['variant'],
                     arm=selected['arm'],benchmark_sha256=selected['benchmark_sha256'],
                     freeze_sha256=selected['freeze_sha256'],completed_updates=s) for s in (8000,FIRST)},
                outer_light_hashes={str(r['step']):r['outer_sha256'] for r in selected['learned_light_witnesses']
                                    if r['step'] in (8000,FIRST)},
                held_route_work=held['work'],held_routes={k:{'shaded':r['shaded'],'trace_hits':r['trace_hits']}
                                             for k,r in held['cases'].items()},
                suffix_observation_sha256=stream_hash(POOL,FIRST,END),
                combined_observation_sha256=stream_hash(POOL,0,END),
                replay_observation_sha256=stream_hash(POOL,*REPLAY),
                base_trainer_sha256=BASE_TRAINER_SHA,
                proposed_trainer_sha256=sha256(trainer_source().encode()).hexdigest())


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    write(args.output,archive_metadata())
