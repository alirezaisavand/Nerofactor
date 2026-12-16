"""One bounded CPU development batch on saved physical and Gate 27 captures."""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch

from experiments import fit_sphere_anchored_moments as v2
from experiments import fit_sphere_moments_v4 as v4
from experiments.analyze_geometry_appearance_gate27 import profile_gain
from experiments.geometry_appearance_gate26 import derivative
from experiments.review_geometry_appearance_gate27 import matched_arms, paired_metrics
from experiments.sphere_moment_fixture import perf
from experiments.train_geometry_appearance_gate27 import load_state
from infrastructure.signatures import require
from scientific_variants import geometry_appearance_gate27 as gate27
from scientific_variants import sphere_analytic_moments as analytic
from scientific_variants import sphere_differential_moments as differential

ROOT=v2.ROOT
BASE='4c56ac260e7750924e2ce9b59958cba3d06e226b'
PROTOCOL=ROOT/'docs/protocols/SPHERE_ANALYTIC_PIVOT_V1.json'
V2_RESULTS=ROOT/'docs/results/anisotropic_geometry/dual-moment-fit-v2/artifact-manifest.json'
V4_RESULTS=ROOT/'docs/results/anisotropic_geometry/dual-moment-fit-v4/artifact-manifest.json'
G27_RESULTS=ROOT/'docs/results/publication_gate27/complete-v1/execution-manifest.json'


def read(path):
    return json.loads(path.read_text())


def verify(path,item):
    digest=item['sha256']
    require(path.stat().st_size==item['bytes'] and v2.v1.digest(path)==digest,f'Detached input {path.name}')
    return path


def inputs():
    v4.authenticate()
    v=read(V4_RESULTS)
    root=Path(v['output'])
    files=v['phases']['first-order-anchor']['files']
    path=verify(root/'first-order-anchor/first-order.npz',files['first-order.npz'])
    receipt=read(verify(root/'first-order-anchor/receipt.json',files['receipt.json']))
    require(receipt['passed'] and receipt['table_sha256']==v2.v1.digest(path),'Physical opening not admitted')
    p=v2.numeric(path)
    anchor=differential.CombinedAnchor(v2.model.ScalarAnchor(**v2.numeric(v2.scalar.ANCHOR_ROOT/'anchor.npz')),
                                        v2.model.ScalarAnchor(**p))
    a=read(V2_RESULTS)
    archive={'V2':v2.numeric(verify(Path(a['output'])/'development-evidence.npz',a['artifacts']['development-evidence.npz']))}
    for label,key in (('V4-Gram','gram'),('V4-first','first-order')):
        archive[label]=v2.numeric(verify(root/key/'development-evidence.npz',v['phases'][key]['files']['development-evidence.npz']))
    return anchor,archive


def axes(p,j,t,k):
    raw=v2.report(p,j,t,k)
    a,b=v2.energy_jac(p,j),v2.energy_jac(t,k)
    names=('normal1','normal2','trace','diagonal','shear')
    raw['axes']={label:dict(conditional=v2.v1.describe(j[:,:144,i],k[:,:144,i],.25),
                            energy=v2.v1.describe(a[...,i],b[...,i],.05)) for i,label in enumerate(names)}
    return raw


@torch.no_grad()
def direct(models,archive,out,plan):
    src=v2.numeric(v2.ARCHIVE/'held-evidence.npz')
    held,cells=v2.v1.cases(512,1,v2.DEVELOPMENT_SEED)
    require(np.array_equal(src['held_cells'],cells),'Development support differs')
    stress=v2.v1.stress_cases()
    cases=tuple(torch.cat(x) for x in zip(held,stress))
    idx=src['independent_index']
    report={}
    arrays={}
    for name,items in (('held',held),('stress',stress),('independent_fine',tuple(x[idx] for x in cases))):
        t,k=(torch.from_numpy(src[name+'_'+j]) for j in ('teacher','teacher_jac'))
        panel={}
        for arm in (*models,'V1',*archive):
            if arm in models:
                p,j=v2.v1.automatic_jacobian(models[arm],items)
                arrays[name+'_'+arm+'_value']=p.numpy()
                arrays[name+'_'+arm+'_jacobian']=j.numpy()
            else:
                source=src if arm=='V1' else archive[arm]
                p,j=(torch.from_numpy(source[name+'_'+x]) for x in ('learned','learned_jac'))
            record=axes(p,j,t,k)
            if name in ('held','stress'):
                record['known_light']=v2.v1.light_descent(p,j,t,k,t+.006*k[:,:,0]-.004*k[:,:,1])
            if name=='independent_fine':
                cof=(j[:,:144,:2]-k[:,:144,:2]).flatten(1).norm(dim=1)/k[:,:144,:2].flatten(1).norm(dim=1).clamp_min(.25)
                record['grazing']=cof[idx>=512][[5,6]].tolist()
            c=(items[0][:,:,2]*items[1]).sum(1)
            _,_,q,_=v2.teacher.physical_state(*items,items[0].new_zeros((len(c),5)))
            width=torch.linalg.eigvalsh(q).sqrt()
            ratio=width[:,1]/width[:,0]
            panel[arm]=record
            record['regions']={key:v2.report(p[mask],j[mask],t[mask],k[mask])
                for key,mask in dict(polar=c>math.cos(math.pi/6),grazing=c<math.cos(math.radians(85)),
                  narrow=width.prod(1).sqrt()<.1,high_ratio=ratio>=8,near_isotropy=ratio<1.1,
                  exact_isotropy=ratio<1+1e-10).items() if bool(mask.any())}
        report[name]=panel
    timing={}
    for arm,net in models.items():
        with torch.enable_grad(),patch.object(np,'math',math,create=True),patch.object(analytic.base,'Moments',lambda:deepcopy(net).float()):
            timing[arm]=perf(sizes=(512,),fitted=net.float())['points'][512]
        net.double()
    report['timing']=timing
    report['physical_gates']={}
    report['screen']={}
    for arm in analytic.ARMS:
        data={k:report[k][arm] for k in ('held','stress','independent_fine')}
        data['independent_fine']=dict(data['independent_fine'],historical_grazing_normal=data['independent_fine']['grazing'])
        data['precision_and_gauge']=v2.v1.precision_and_gauge(models[arm],tuple(x[idx] for x in cases))
        data['teacher_convergence_v1']=read(v2.ARCHIVE/'accuracy.json')['teacher_convergence']
        report['physical_gates'][arm]=v2.gates(data,timing[arm])
        gains={}
        for kind in ('held','stress'):
            m=report[kind][arm]['known_light']
            control=report[kind]['scalar']['known_light']
            require(m['defined']==control['defined'] and m['undefined']==control['undefined'],'Known-light support differs')
            gains[kind]=control['wrong_or_flat']-m['wrong_or_flat']
        p=plan['screen']
        useful=arm!='scalar' and timing[arm]['T_over_G']<=4 and (
            (gains['held']>=p['held_improvement'] and gains['stress']>=-p['stress_regression']) or
            (gains['stress']>=p['stress_improvement'] and gains['held']>=-p['held_regression']))
        report['screen'][arm]=dict(wrong_or_flat_reduction=gains,decode=useful)
    np.savez(out/'analytic-captures.npz',**arrays)
    v2.v1.write(out/'direct.json',report)
    return any(x['decode'] for x in report['screen'].values())


@torch.no_grad()
def feature(net,data):
    rows=torch.from_numpy(np.repeat(data['fields'],len(data['offsets']),axis=0))
    offsets=torch.from_numpy(np.tile(data['offsets'],(len(data['fields']),1)))
    frame,view=gate27.frame_and_view(rows,offsets)
    q=torch.diag_embed(rows[:,6:].square())
    n,u=frame[:,:,2],frame[:,:,:2]
    return net.physical(n,view,q,u)[0].float().numpy()


def gain_sign(spec,diffuse,truth,ref,eligible,f):
    cfg=f['nuisance']
    counts=[0,0,0]
    for ids in cfg['held_multiview_rows']:
        for center in cfg['centers']:
            if center==0 or not eligible[ids][:,[0,center]].all():
                continue
            j=center*9
            target=truth[ids,0]
            grads=[]
            for slab in (spec,ref):
                curve=np.array([profile_gain(slab[ids,off],diffuse[ids,off],target,cfg['log_gain_bounds'])[0]
                                for off in range(j,j+9)])
                fine=derivative(curve,f['difference_step'],True)
                coarse=derivative(curve,f['difference_step'],False)
                tol=cfg['profile_gradient_tolerance']
                if np.linalg.norm(fine-coarse)>tol[0]+tol[1]*np.linalg.norm(fine):
                    break
                grads.append(fine)
            counts[0]+=1
            if len(grads)==2 and min(np.linalg.norm(a) for a in grads)>f['gradient_min_norm']:
                counts[1]+=1
                counts[2]+=int(grads[0]@grads[1]<0)
    return dict(groups_eligible=counts[0],groups_defined=counts[1],wrong=counts[2])


def decode(models,out,plan,deadline):
    root=Path(read(G27_RESULTS)['batch'])
    manifest=read(root/'artifact-manifest.json')
    require(v2.v1.digest(root/'freeze.json')==manifest['freeze_sha256'],'Gate 27 freeze differs')
    f=read(root/'freeze.json')
    fit,held,old=(v2.numeric(verify(root/k,manifest['files'][k])) for k in
                      ('reference/fit.npz','reference/held.npz','predictions/held.npz'))
    ids=np.flatnonzero(fit['eligible'][:,0]).astype(np.int64)
    cache=out/'fit-only'
    cache.mkdir()
    features={}
    for arm,net in models.items():
        v=feature(net,fit)
        np.savez(cache/(arm+'.npz'),pixel=ids,feature=v[ids],energy=fit['energy'][ids,0].astype('f4'))
        features[arm]=feature(net,held)
    predictions={}
    history={}
    scores={}
    comparisons={}
    nuisance={}
    for i,light in enumerate(f['lights']):
        rgb=cache/(light+'.npz')
        np.savez(rgb,pixel=ids,rgb=fit['components'][ids,0,i,2].astype('f4'),diffuse=fit['components'][ids,0,i,0].astype('f4'))
        diffuse,truth=held['components'][:,:,i,:2,:].transpose(2,0,1,3)
        for seed in f['seeds']:
            prefix=f'{light}-{seed}'
            group={}
            for arm in analytic.ARMS:
                key=f'{prefix}-{arm}'
                directory=out/key
                cmd=[sys.executable,'-I','-B',str(ROOT/'experiments/train_geometry_appearance_gate27.py')]
                kw=dict(arm='A',light=light,seed=seed,geometry=cache/(arm+'.npz'),rgb=rgb,out=directory,
                        updates=f['updates'],batch=f['batch'],slots=1,cap=f['updates']*f['batch'],
                        min_fit=f['minimum_fit'],threads=4,lr=f['learning_rate'])
                require(f['updates']==1000 and f['batch']==16 and len(history)<18,'Decoder budget differs')
                cmd.extend(str(x) for pair in kw.items() for x in ('--'+pair[0].replace('_','-'),pair[1]))
                with (out/(key+'.log')).open('x') as log:
                    subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=max(1,deadline-monotonic()))
                history[key]=read(directory/'receipt.json')
                model=load_state(directory/'weights.npz')
                with torch.no_grad():
                    output=(model(torch.from_numpy(features[arm]))*gate27.SCALE).numpy()
                value=output.reshape(truth.shape)*held['energy'].astype('f4')
                group[arm]=predictions[key]=value
            receipts=[history[f'{prefix}-{arm}'] for arm in analytic.ARMS]
            require(len({r['initial_state_sha256'] for r in receipts})==len({r['photometric_tape_sha256'] for r in receipts})==1,
                    'Decoder pairing differs')
            a=read(verify(root/f'decoders/{prefix}-A/receipt.json',manifest['files'][f'decoders/{prefix}-A/receipt.json']))
            require(a['photometric_tape_sha256']==receipts[0]['photometric_tape_sha256'],'Archived photometric tape differs')
            group.update({k:old[f'{prefix}-{k}'] for k in ('A','B','C','D')})
            scores[prefix]={k:paired_metrics(p,truth,diffuse,held['eligible'],f) for k,p in group.items()}
            comparisons[prefix]=matched_arms(group,held['eligible'],truth,diffuse,f)
            if light==f['nuisance']['light']:
                nuisance[prefix]={k:gain_sign(p,diffuse,truth+diffuse,truth,held['eligible'],f) for k,p in group.items()}
    result=dict(scores=scores,matched=comparisons,shared_gain_profile=nuisance,histories=history,
                fit_records=len(ids),work=sum(x['prediction_point_evaluations'] for x in history.values()))
    require(len(history)==18 and result['work']==288000,'Incomplete decoder batch')
    np.savez(out/'decoder-predictions.npz',**predictions)
    v2.v1.write(out/'decoders.json',result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    plan=read(PROTOCOL)
    require(str(args.output)==plan['output'] and len(os.sched_getaffinity(0))==4 and os.environ.get('CUDA_VISIBLE_DEVICES')=='',
            'Unexpected output or CPU affinity')
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==BASE,'Wrong source base')
    start=monotonic()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    anchor,archive=inputs()
    models={k:analytic.AnalyticMoments(deepcopy(anchor),k).double() for k in analytic.ARMS}
    args.output.mkdir()
    identity=dict(protocol_sha256=v2.v1.digest(PROTOCOL),base=BASE,sources={str(p.relative_to(ROOT)):v2.v1.digest(p)
                for p in (Path(__file__).resolve(),Path(analytic.__file__).resolve(),V2_RESULTS,V4_RESULTS,G27_RESULTS)})
    v2.v1.write(args.output/'configuration.json',dict(plan=plan,**identity))
    try:
        advanced=direct(models,archive,args.output,plan)
        if advanced:
            decode(models,args.output,plan,start+3570)
        v2.v1.write(args.output/'receipt.json',dict(completed=True,decoder_ran=advanced,seconds=monotonic()-start,
                                                   teacher_directions=0,final_admission='unmeasured'))
    except BaseException as exc:
        v2.v1.write(args.output/'failure.json',dict(error=repr(exc),seconds=monotonic()-start))
        raise


if __name__=='__main__':
    main()
