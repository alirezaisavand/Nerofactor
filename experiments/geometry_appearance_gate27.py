"""Bounded Gate 27 acquisition, fit dispatch, numeric evaluation and finalization."""
import argparse
from collections import Counter
import itertools
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import geometry_appearance_gate27 as g
from benchmarks.geometry_appearance_gate26 import Environment, scalar_fg
from experiments.geometry_appearance_gate26 import stencil
from experiments.train_geometry_appearance_gate27 import load_state, numpy_state, state_id
from scientific_variants import geometry_appearance_gate27 as model


def npz(path,**arrays):
    with path.open('xb') as stream:
        np.savez(stream,**arrays)


def numeric(path):
    with np.load(path,allow_pickle=False) as values:
        return dict(values)


def item(path):
    return dict(bytes=path.stat().st_size,sha256=g.digest(path))


def check_storage(out,limit):
    g.require(sum(x.stat().st_size for x in out.rglob('*') if x.is_file())<=limit,'Output cap reached')


def json_value(value):
    return value.tolist() if isinstance(value,np.ndarray) else value


def observations(f,out,budget):
    fit,held,sweep,landscape=g.inventory(f)
    h=f['difference_step']
    gradient_parts=[stencil(c,h) for c in f['centers_rad']]
    gradient=np.concatenate(gradient_parts)
    grid=np.array(list(itertools.product(f['landscape_axis'],repeat=2)))
    layout={
        'fit':(fit, [np.zeros((1,2))], None),
        'held':(np.concatenate(list(held.values())),gradient_parts,np.repeat(list(held),[len(a) for a in held.values()])),
        'sweep':(sweep, [np.zeros((1,2))], None),
        'landscape':(landscape,[p[None] for p in grid],None),
    }
    lights=[Environment(v,lambda _,n:budget.charge('reference_directions',n)) for v in f['lights'].values()]
    refinements=Counter()
    ref=out/'reference'
    ref.mkdir()
    fit_out=out/'fit'
    fit_out.mkdir()
    supports={}
    from benchmarks.geometry_appearance_gate26 import physical_specular
    f0=.04*(1-f['metallic'])+f['metallic']*np.array(f['color'])
    with (ref/'convergence.jsonl').open('x',buffering=1) as journal:
        def log(row):
            journal.write(json.dumps(row,default=json_value,allow_nan=False,separators=(',',':'))+'\n')
        order,scores=g.choose_order(f,fit,lights,budget,refinements,log)
        g.write(ref/'quadrature-selection.json',dict(chosen_order=order,scores=scores))
        g.require(order is not None,'No prespecified small quadrature meets the physical calibration gate')
        for name,(cases,panels,cohorts) in layout.items():
            values,energies,flags,oracle=[],[],[],[]
            all_offsets=np.concatenate(panels)
            for i,row in enumerate(cases):
                y=[];w=[];passed=[]
                for j,offsets in enumerate(panels):
                    (ref_rgb,energy),record,coarse=g.converged(row,offsets,lights,f,budget,refinements,name)
                    log(dict(phase=name,id=i,part=j,checks=record,failed_coarse=coarse))
                    y.append(ref_rgb);w.append(energy);passed.append(record[-1]['passed'])
                values.append(np.concatenate(y));energies.append(np.concatenate(w));flags.append(passed)
                if name!='fit':
                    frame,wo=g.reference_geometry(row,all_offsets)
                    rgb,_,_=physical_specular(frame,wo,row[6:],f0,lights,order,
                        lambda _,n:budget.charge('reference_directions',n),bands=False)
                    oracle.append(rgb)
            arrays=dict(fields=cases,offsets=all_offsets,components=np.stack(values),energy=np.stack(energies),
                        eligible=np.array(flags,dtype=bool))
            if cohorts is not None:
                arrays['cohort']=cohorts
            if oracle:
                arrays['known_light_selected_order_specular']=np.stack(oracle)
            npz(ref/(name+'.npz'),**arrays)
            supports[name]=dict(rows=len(cases),part_count=len(panels),passed=int(arrays['eligible'].sum()))
    g.require(len(gradient)==len(f['centers_rad'])*9,'Gradient stencil size differs')
    g.write(ref/'receipt.json',dict(order=order,counts=supports,refinements=dict(refinements),work=dict(budget.work)))
    return ref,fit_out,order


@torch.no_grad()
def cache_fit(f,source,fit_dir,order,budget):
    data=numeric(source/'fit.npz')
    selected=np.flatnonzero(data['eligible'][:,0])
    g.require(len(selected)>=f['minimum_fit'],'Too little common fitting support')
    color=np.array(f['color'])
    f0=torch.tensor(.04*(1-f['metallic'])+f['metallic']*color)
    offset=torch.zeros((min(len(selected),16),2),dtype=torch.float64)
    fields=torch.from_numpy(data['fields'][selected])
    parts={arm:[] for arm in model.ARMS}
    kernel=[]
    for i in range(0,len(fields),16):
        row=fields[i:i+16]
        n=len(row);widths=row[:,6:]
        frame,wo=model.frame_and_view(row,offset[:n])
        for arm in ('A','B'):
            parts[arm].append(model.native_features(arm,frame,wo,widths).numpy())
        for arm,k in (('C',f['C_order']),('D',order)):
            budget.charge('geometry_direction_slots',n*4*k*k)
            world,w,fifth=model.slope_samples(frame,wo,widths,k)
            if arm=='C':
                parts[arm].append(model.physical_features(world,w,fifth).numpy())
            else:
                parts[arm].append(model.sh(world).numpy())
                kernel.append(model.kernel_weight(w,fifth,f0).float().numpy())
    for arm in model.ARMS:
        ar=np.concatenate(parts[arm])
        if arm=='D':
            npz(fit_dir/'D.npz',pixel=selected,angular=ar,kernel=np.concatenate(kernel))
        else:
            npz(fit_dir/(arm+'.npz'),pixel=selected,feature=ar,energy=data['energy'][selected,0].astype(np.float32))
    rr=data['components'][selected,0]
    for i,light in enumerate(f['lights']):
        npz(fit_dir/(light+'.npz'),pixel=selected,rgb=rr[:,i,2].astype(np.float32),
            diffuse=rr[:,i,0].astype(np.float32))


def fit_models(f,args,fit,order,out,budget):
    models=out/'decoders'
    models.mkdir()
    info={}
    entries=f['histories']
    for entry in entries:
        light,arm,seed=(entry[k] for k in ('light','arm','seed'))
        rows=4*order**2 if arm=='D' else 1
        units=f['batch']*f['updates']*rows
        budget.charge('fit_decoder_points',units)
        model_dir=models/f'{light}-{seed}-{arm}'
        command=[sys.executable,'-I','-B',str(g.ROOT/'experiments/train_geometry_appearance_gate27.py')]
        options=dict(light=light,arm=arm,seed=seed,geometry=fit/(arm+'.npz'),rgb=fit/(light+'.npz'),
                     out=model_dir,updates=f['updates'],batch=f['batch'],slots=4*order**2,lr=f['learning_rate'],
                     cap=units,min_fit=f['minimum_fit'],threads=f['runtime']['threads'])
        for name,value in options.items():
            command.extend(('--'+name.replace('_','-'),str(value)))
        with (models/(model_dir.name+'.log')).open('x') as log:
            subprocess.run(command,cwd=models,stdout=log,stderr=subprocess.STDOUT,check=True,
                           timeout=max(1,budget.deadline-time.monotonic()))
        capture=json.loads((model_dir/'receipt.json').read_text())
        capture.update(weights=item(model_dir/'weights.npz'))
        g.require(capture['optimizer_updates']==f['updates'] and capture['prediction_point_evaluations']==units,
                  'Fitting work disagrees')
        info[light,seed,arm]=model_dir,capture
        check_storage(out,f['runtime']['output_bytes'])
    for seed in f['seeds']:
        rows=[v for (_,s,_),(_,v) in info.items() if s==seed]
        g.require(len({v['initial_state_sha256'] for v in rows})==
                  len({v['photometric_tape_sha256'] for v in rows})==1,'Paired initialization or photometric stream differed')
    g.write(models/'manifest.json',{f'{light}-{s}-{a}':v for (light,s,a),(_,v) in info.items()})
    return info


def actual_gradients(network,arm,row,offset,energy,order,c_order,f0,work):
    """Directional graph includes transport and moving support, with energy term restored separately."""
    field=torch.from_numpy(row[None])
    u=torch.from_numpy(offset[None].copy()).requires_grad_(True)
    e=torch.tensor(energy[None],dtype=torch.float32)
    slots=4*order**2 if arm=='D' else 1
    work.charge('eval_decoder_points',slots)
    work.charge('geometry_direction_slots',4*(order if arm=='D' else c_order)**2 if arm in ('C','D') else 0)
    val=model.predict(network,arm,field,u,e,f0,order if arm=='D' else c_order)[0]
    return np.stack([torch.autograd.grad(component,u,retain_graph=j<2)[0][0].detach().numpy()
                     for j,component in enumerate(val)])


def score(f,reference,order,info,out,budget):
    expected={(v['light'],v['seed'],v['arm']) for v in f['histories']}
    g.require(set(info)==expected,'Incomplete model inventory')
    models={k:load_state(v[0]/'weights.npz') for k,v in info.items()}
    g.require(all(state_id(numpy_state(models[k]))==v[1]['final_state_sha256'] for k,v in info.items()),
              'Decoder numeric reload changed')
    folder=out/'predictions';folder.mkdir()
    elapsed={}
    f0=torch.tensor(.04*(1-f['metallic'])+f['metallic']*np.array(f['color']),dtype=torch.float64)
    native_lut=np.fromfile(model.NATIVE/'assets/bsdf_256_256.bin',dtype='<f4').reshape(256,256,2).astype(float)
    for kind in ('fit','held','sweep','landscape'):
        began=time.monotonic()
        decodes=Counter()
        data=numeric(reference/(kind+'.npz'))
        fields=data['fields'];offsets=data['offsets']
        shape=(len(fields),len(offsets))
        row=torch.from_numpy(np.repeat(fields,len(offsets),axis=0))
        offset=torch.from_numpy(np.tile(offsets,(len(fields),1)))
        energy=torch.from_numpy(data['energy'].reshape(-1,3).astype(np.float32))
        preds={k:[] for k in models}
        swaps={k:[] for k in models if k[2] in ('A','B')}
        with torch.no_grad():
            for j in range(0,len(row),16):
                block=row[j:j+16];u=offset[j:j+16];en=energy[j:j+16]
                frame,wo=model.frame_and_view(block,u)
                widths=block[:,6:]
                geometry={}
                for arm in ('A','B'):
                    geometry[arm]=(model.native_features(arm,frame,wo,widths),en)
                for arm,quad in (('C',f['C_order']),('D',order)):
                    budget.charge('geometry_direction_slots',len(en)*4*quad*quad)
                    wi,w,fresnel=model.slope_samples(frame,wo,widths,quad)
                    geometry[arm]=((model.physical_features(wi,w,fresnel),en) if arm=='C'
                                    else (model.sh(wi),model.kernel_weight(w,fresnel,f0)))
                cos=(frame[:,:,2]*wo).sum(-1).numpy()
                fg=np.stack([scalar_fg(native_lut,np.array([c]),2*w*w,f0.numpy())[0]
                             for c,w in zip(cos,widths.numpy())])
                for k,net in models.items():
                    arm=k[2]
                    feat,weight=geometry[arm]
                    budget.charge('eval_decoder_points',len(en)*(4*order**2 if arm=='D' else 1))
                    started=time.monotonic()
                    if arm=='D':
                        rgb=model.integrate_learned(net,feat,weight)
                    else:
                        decoded=net(feat)*model.SCALE
                        rgb=decoded*weight
                        if k in swaps:
                            swaps[k].append(decoded.numpy()*fg)
                    decodes[f'{k[0]}-{k[1]}-{arm}']+=time.monotonic()-started
                    g.require(bool(torch.isfinite(rgb).all()),'Nonfinite held prediction')
                    preds[k].append(rgb.numpy())
        capture={f'{light}-{s}-{a}':np.concatenate(v).reshape(*shape,3) for (light,s,a),v in preds.items()}
        capture.update({f'{light}-{s}-{a}-FG':np.concatenate(v).reshape(*shape,3) for (light,s,a),v in swaps.items()})
        npz(folder/(kind+'.npz'),**capture)
        elapsed[kind]=dict(seconds=time.monotonic()-began,decoder_seconds=dict(decodes))
    held=numeric(reference/'held.npz')
    # One fully recomputed live D graph per light/seed, checked against the
    # frozen 0.001-radian saved prediction stencil by the offline verifier.
    k=f['gradient_audit_held_index']
    center=held['offsets'][9]
    witness={}
    gradient_cost={}
    for key,network in models.items():
        if key[2]!='D':
            continue
        start=time.monotonic()
        j=actual_gradients(network,'D',held['fields'][k],center,held['energy'][k,9],order,f['C_order'],f0,budget)
        witness[f'{key[0]}-{key[1]}-D']=j.tolist()
        gradient_cost[f'{key[0]}-{key[1]}-D']=dict(seconds=time.monotonic()-start,backward_calls=3)
    g.write(folder/'live-gradient-witness.json',dict(row=k,stencil_center=1,values=witness))
    g.write(folder/'evaluation-cost.json',dict(scopes=elapsed,live_gradient=gradient_cost))
    return models


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('preflight','run'))
    p.add_argument('--commit',required=True)
    p.add_argument('--freeze',required=True)
    p.add_argument('--auth',type=Path,required=True)
    p.add_argument('--auth-sha256',required=True)
    args=p.parse_args()
    f=g.plan(args.freeze)
    g.require(g.digest(args.auth)==args.auth_sha256 and
              json.loads(args.auth.read_text())==g.authorization(f,args.commit,args.freeze),'Exact Gate 27 approval required')
    g.require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=g.ROOT,text=True).strip()==args.commit and
              not subprocess.check_output(['git','status','--porcelain'],cwd=g.ROOT),'Use the clean authorized commit')
    out=Path(f['output'])
    if args.phase=='preflight':
        g.require(not os.path.lexists(out),'Gate 27 output must be fresh')
        g.require(shutil.disk_usage(out.parent).free>f['runtime']['output_bytes'],'Insufficient Gate 27 storage')
        print(out)
        return
    g.require(out.is_dir() and {p.name for p in out.iterdir()}<={
        'freeze.json','authorization.json','host-console.txt','tmux-server.pid'},'Unexpected run evidence')
    g.require(g.digest(out/'freeze.json')==args.freeze and g.digest(out/'authorization.json')==args.auth_sha256,
              'Detached launch copies')
    g.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))==f['runtime']['threads'] and
              sys.version.split()[0]==f['runtime']['python'] and
              torch.__version__==f['runtime']['torch'] and np.__version__==f['runtime']['numpy'],
              'Frozen CPU runtime mismatch')
    torch.set_num_threads(f['runtime']['threads'])
    torch.set_num_interop_threads(1)
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    began=time.monotonic()
    budget=g.CounterBudget(f['limits'],began+f['runtime']['cooperative_seconds'])
    receipt=dict(status='partial',commit=args.commit,freeze_sha256=args.freeze,authorization_sha256=args.auth_sha256,
                 historical_checkpoint_loads=0,geometry_optimizer_updates=0,
                 cpu_affinity=sorted(os.sched_getaffinity(0)))
    try:
        reference,fit,order=observations(f,out,budget)
        check_storage(out,f['runtime']['output_bytes'])
        cache_fit(f,reference,fit,order,budget)
        check_storage(out,f['runtime']['output_bytes'])
        info=fit_models(f,args,fit,order,out,budget)
        networks=score(f,reference,order,info,out,budget)
        from experiments.analyze_geometry_appearance_gate27 import report, nuisance
        result=report(f,reference,out/'predictions',out)
        nuisance(f,order,reference,out,networks,result,budget)
        check_storage(out,f['runtime']['output_bytes'])
        budget.charge('eval_decoder_points',0)
        files={p.relative_to(out).as_posix():item(p) for p in sorted(out.rglob('*')) if p.is_file() and
               p.name not in ('host-console.txt','host-exit-code.txt')}
        budget.charge('eval_decoder_points',0)
        g.write(out/'artifact-manifest.json',dict(files=files,commit=args.commit,freeze_sha256=args.freeze))
        receipt.update(status='complete',order=order,histories=len(info),optimizer_updates=len(info)*f['updates'])
    except BaseException as exc:
        receipt['failure']=str(exc)
        raise
    finally:
        receipt.update(work=dict(budget.work),wall_seconds=time.monotonic()-began,
                       peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        g.write(out/'receipt.json',receipt)


if __name__=='__main__':
    main()
