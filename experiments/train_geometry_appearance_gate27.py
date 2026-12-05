"""Gate 27 fitting worker. Only the fit-only numeric package enters optimization."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from infrastructure.signatures import require
from scientific_variants import geometry_appearance_gate27 as model


def numpy_state(network):
    return {k:v.detach().cpu().numpy().copy() for k,v in network.state_dict().items()}


def state_id(state):
    key=sha256()
    for name,values in sorted(state.items()):
        key.update(name.encode()+str(values.dtype).encode()+str(values.shape).encode()+values.tobytes())
    return key.hexdigest()


def load_state(path):
    network=model.lighting_decoder(0)
    destination=network.state_dict()
    with np.load(path,allow_pickle=False) as archive:
        require(set(archive.files)==set(destination),'Foreign learned decoder export')
        arrays={name:torch.from_numpy(archive[name]) for name in destination}
    require(all(t.shape==destination[k].shape and t.dtype==destination[k].dtype and torch.isfinite(t).all()
                for k,t in arrays.items()),'Invalid learned decoder state')
    network.load_state_dict(arrays,strict=True)
    return network.eval().requires_grad_(False)


def only(path,fields):
    with np.load(path,allow_pickle=False) as data:
        require(set(data.files)==set(fields),f'Unexpected fitting fields in {path.name}')
        result={k:data[k] for k in fields}
    require(all(np.isfinite(value).all() for value in result.values()),'Nonfinite fitting package')
    return result


def char_loss(pred,target):
    return (torch.sqrt((pred-target).square().sum(-1)+.001)-.001**.5).mean()


def train(args):
    began=time.monotonic()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    arm=args.arm
    target=only(args.rgb,('pixel','rgb','diffuse'))
    columns=('pixel','angular','kernel') if arm=='D' else ('pixel','feature','energy')
    fit=only(args.geometry,columns)
    ids=target.pop('pixel')
    np.testing.assert_array_equal(fit.pop('pixel'),ids)
    n=len(ids)
    require(ids.dtype==np.int64 and np.array_equal(ids,np.unique(ids)) and n>=args.min_fit,'Fit support differs')
    require(all(x.dtype==np.float32 for x in (*fit.values(),*target.values())) and
            all(x.shape==(n,3) for x in target.values()),'Unexpected fit dtype or target shape')
    if arm=='D':
        require(fit['angular'].shape==(n,args.slots,72) and fit['kernel'].shape==(n,args.slots,3) and
                (fit['kernel']>=0).all(),'Invalid fit-only incidence cache')
    else:
        require(fit['feature'].shape==(n,144) and fit['energy'].shape==(n,3) and
                (fit['energy']>0).all(),'Invalid integrated feature cache')
    fit={k:torch.from_numpy(v) for k,v in fit.items()}
    target={k:torch.from_numpy(v) for k,v in target.items()}
    network=model.lighting_decoder(args.seed)
    params=sum(x.numel() for x in network.parameters() if x.requires_grad)
    require(params==170246,'Unexpected decoder capacity')
    init=state_id(numpy_state(network))
    optimizer=torch.optim.Adam(network.parameters(),lr=args.lr)
    generator=np.random.default_rng(args.seed+2900)
    tape=generator.integers(0,n,size=(args.updates,args.batch),dtype=np.int64)
    tape_hash=sha256(ids[tape].tobytes()).hexdigest()
    workload=args.updates*args.batch*(args.slots if arm=='D' else 1)
    require(workload<=args.cap,'Fitting point-evaluation cap')
    args.out.mkdir()
    logs=[]
    wall_model=0.
    for step,indices in enumerate(tape,1):
        z=torch.from_numpy(indices)
        rgb=target['rgb'][z]
        d=target['diffuse'][z]
        start=time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        if arm=='D':
            pred=model.integrate_learned(network,fit['angular'][z],fit['kernel'][z])
        else:
            pred=network(fit['feature'][z])*model.SCALE*fit['energy'][z]
        loss=char_loss(d+pred,rgb)
        require(bool(torch.isfinite(loss)),'Nonfinite learned appearance loss')
        loss.backward()
        require(all(x.grad is not None and bool(torch.isfinite(x.grad).all()) for x in network.parameters()),
                'Nonfinite or detached learned appearance gradients')
        optimizer.step()
        wall_model+=time.monotonic()-start
        if step in (1,args.updates) or step%100==0:
            logs.append(dict(step=step,loss=float(loss.detach()),model_seconds=wall_model))
            with (args.out/'progress.jsonl').open('a') as stream:
                stream.write(json.dumps(logs[-1])+'\n')
    state=numpy_state(network)
    require(all(np.isfinite(x).all() for x in state.values()) and state_id(state)!=init,
            'Invalid or unchanged decoder endpoint')
    with (args.out/'weights.npz').open('xb') as stream:
        np.savez_compressed(stream,**state)
    receipt=dict(status='complete',arm=arm,light=args.light,seed=args.seed,trainable_parameters=params,
        initial_state_sha256=init,final_state_sha256=state_id(state),optimizer_updates=args.updates,lr=args.lr,
        batch_size=args.batch,photometric_records=n,photometric_tape_sha256=tape_hash,
        prediction_point_evaluations=workload,model_seconds=wall_model,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        wall_seconds=time.monotonic()-began,files=list(columns),target_files=['pixel','rgb','diffuse'])
    with (args.out/'receipt.json').open('x') as stream:
        json.dump(receipt,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=model.ARMS,required=True)
    p.add_argument('--light',required=True)
    for key in ('geometry','rgb','out'):
        p.add_argument('--'+key,type=Path,required=True)
    for key in ('seed','updates','batch','slots','cap','min-fit','threads'):
        p.add_argument('--'+key,type=int,required=True)
    p.add_argument('--lr',type=float,required=True)
    train(p.parse_args())
