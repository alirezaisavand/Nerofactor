"""Gate 27 decoder transfer for three immutable learned appearance exports."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch

from experiments import evaluate_sphere_analytic_moments as ap
from experiments.sphere_moment_fixture import perf
from experiments.train_geometry_appearance_gate27 import numpy_state,state_id
from infrastructure.signatures import require

ROOT=ap.ROOT
BASE='ea2d6d2360aaf95d7af0895c14c5db906e7b6a9e'
RESULTS=ROOT/'docs/results/anisotropic_geometry'
PARENT=RESULTS/'analytic-pivot-v1'
CONTROLS=PARENT/'artifact-manifest.json'
PLAN=ROOT/'docs/protocols/SPHERE_LEARNED_TRANSFER_V1.json'
ARMS=('V2','V3-width128','V4-first-order')


def load_models(anchor):
    r2,r3,r4=(ap.read(RESULTS/f'dual-moment-fit-v{k}'/'artifact-manifest.json') for k in (2,3,4))
    listed=[
        (Path(r2['output']),r2['artifacts']),
        (Path(r3['output'])/'width128',r3['phases']['width128']['artifacts']),
        (Path(r4['output'])/'first-order',r4['phases']['first-order']['files'])]
    models,witness={},{}
    for i,(label,(root,files)) in enumerate(zip(ARMS,listed)):
        path=ap.verify(root/'model.npz',files['model.npz'])
        capture=ap.v2.numeric(ap.verify(root/'development-evidence.npz',files['development-evidence.npz']))
        receipt=ap.read(ap.verify(root/'receipt.json',files['receipt.json']))
        require(receipt['updates']==30000 and receipt['final_admission']=='unmeasured' and
                receipt['artifacts']['model.npz']==files['model.npz']['sha256'],'Detached encoder export')
        require(not receipt.get('development_pass',receipt.get('meets_development_thresholds',False)),
                'Unexpected source development disposition')
        net=(ap.differential.DifferentialMoments(deepcopy(anchor)) if i==2
             else ap.v2.model.AnchoredMoments(deepcopy(anchor.scalar))).float()
        arrays=ap.v2.numeric(path)
        width=(64,128,128)[i]
        require(arrays['0.weight'].shape==(width,4),'Unexpected hidden width')
        if width==128:
            net.map=torch.nn.Sequential(torch.nn.Linear(4,width),torch.nn.SiLU(),torch.nn.Linear(width,width),
                        torch.nn.SiLU(),torch.nn.Linear(width,net.map[-1].out_features))
        names=net.map.state_dict()
        require(set(arrays)==set(names) and all(a.dtype==np.float32 and np.isfinite(a).all() and
                a.shape==names[k].shape for k,a in arrays.items()),'Foreign numeric encoder')
        net.map.load_state_dict({k:torch.from_numpy(x) for k,x in arrays.items()},strict=True)
        net.double().eval().requires_grad_(False)
        items=ap.v2.v1.stress_cases()
        with torch.no_grad():
            p,j=ap.v2.v1.automatic_jacobian(net,items)
            value=float((p-torch.from_numpy(capture['stress_learned'])).abs().max())
            derivative=float((j-torch.from_numpy(capture['stress_learned_jac'])).abs().max())
        require(value<=2e-8 and derivative<=2e-7,'Saved stress prediction or derivative replay differs')
        witness[label]=dict(encoder_sha256=files['model.npz']['sha256'],width=width,
                            stress_value_max_abs=value,stress_jacobian_max_abs=derivative)
        models[label]=net
    return models,witness


def controls():
    evidence=ap.read(CONTROLS)
    root=Path(evidence['output'])
    listed=evidence['files']
    config=ap.read(ap.verify(root/'configuration.json',listed['configuration.json']))
    require(config['plan']['gate27']==ap.read(ap.PROTOCOL)['gate27'],'Analytic controls used different decoder criteria')
    prior=ap.v2.numeric(ap.verify(root/'decoder-predictions.npz',listed['decoder-predictions.npz']))
    legacy=Path(ap.read(ap.G27_RESULTS)['batch'])
    frozen=ap.read(ROOT/'docs/results/publication_gate27/complete-v1/frozen-artifact-manifest.json')
    require(ap.v2.v1.digest(legacy/'freeze.json')==frozen['freeze_sha256'],'Gate 27 freeze differs')
    policy=ap.read(legacy/'freeze.json')
    inputs=['reference/fit.npz','reference/held.npz','predictions/held.npz']
    inputs.extend(f'decoders/{light}-{s}-A/receipt.json' for light in policy['lights'] for s in policy['seeds'])
    for key in inputs:
        ap.verify(legacy/key,frozen['files'][key])
    fit=ap.v2.numeric(legacy/'reference/fit.npz')
    ids=np.flatnonzero(fit['eligible'][:,0]).astype(np.int64)
    receipts={}
    for light in policy['lights']:
        for seed in policy['seeds']:
            key=f'{light}-{seed}'
            tape=np.random.default_rng(seed+2900).integers(0,len(ids),size=(policy['updates'],policy['batch']),dtype=np.int64)
            digest=sha256(ids[tape].tobytes()).hexdigest()
            init=state_id(numpy_state(ap.gate27.lighting_decoder(seed)))
            for name in ('scalar','first','covariance'):
                tag=f'{key}-{name}'
                p=ap.read(ap.verify(root/tag/'receipt.json',listed[tag+'/receipt.json']))
                require(p['initial_state_sha256']==init and p['photometric_tape_sha256']==digest and
                        (p['optimizer_updates'],p['batch_size'],p['lr'],p['photometric_records'],p['trainable_parameters'])
                        ==(policy['updates'],policy['batch'],policy['learning_rate'],len(ids),170246),
                        'Archived analytic control incompatible')
                receipts[tag]=dict(initializer=init,tape_sha256=digest)
    return prior,legacy,policy,receipts


def append_and_score(out,prior,legacy,f,cfg):
    tools=runpy.run_path(str(PARENT/'plot-and-score.py'))
    result=ap.read(out/'decoders.json')
    held=ap.v2.numeric(legacy/'reference/held.npz')
    pred=ap.v2.numeric(out/'decoder-predictions.npz')
    old=ap.v2.numeric(legacy/'predictions/held.npz')
    for i,light in enumerate(f['lights']):
        diffuse,truth=held['components'][:,:,i,:2,:].transpose(2,0,1,3)
        for seed in f['seeds']:
            tag=f'{light}-{seed}'
            models={k:pred[f'{tag}-{k}'] for k in ARMS}
            models.update({k:prior[f'{tag}-{k}'] for k in ('scalar','first','covariance')})
            models.update({k:old[f'{tag}-{k}'] for k in ('A','B','C','D')})
            result['scores'][tag]={k:ap.paired_metrics(p,truth,diffuse,held['eligible'],f) for k,p in models.items()}
            result['matched'][tag]=ap.matched_arms(models,held['eligible'],truth,diffuse,f)
            if light==f['nuisance']['light']:
                result['shared_gain_profile'][tag]={k:ap.gain_sign(p,diffuse,truth+diffuse,truth,held['eligible'],f)
                                                    for k,p in models.items()}
    summary={}
    for arm in ARMS:
        scores=lambda b,scope,light=None:tools['orientations'](result,arm,b,scope,light)
        pooled={k:{j:scores(k,j) for j in ('total','specular')} for k in ('scalar','first','A','C','D')}
        per_light={l:{k:{j:scores(k,j,l) for j in ('total','specular')} for k in pooled} for l in f['lights']}
        ratio={k:float(tools['total_rmse'](result,arm)/tools['total_rmse'](result,k)) for k in pooled}
        gates=dict(pooled=all(pooled[b][k]['improvement_pp']>=cfg['pooled_total_and_specular_required_improvement_pp_over_scalar_and_A']
                              for b in ('scalar','A') for k in ('total','specular')),
                   per_light=all(c['C'][k]['improvement_pp']>=-cfg['maximum_descent_regression_pp_per_light_compared_to_C']
                                 for c in per_light.values() for k in ('total','specular')),
                   rgb=all(ratio[k]<=cfg['maximum_held_RGB_rmse_ratio_to_scalar_and_A'] for k in ('scalar','A')))
        summary[arm]=dict(pooled=pooled,per_light=per_light,rmse_ratios=ratio,gates=gates,ready=all(gates.values()))
    all_arms=(*ARMS,'scalar','first','covariance','A','B','C','D')
    totals={k:{j:dict(wrong=sum(z[k][j]['wrong_descent'] for z in result['scores'].values()),
                      resolved=sum(z[k][j]['resolved'] for z in result['scores'].values())) for j in ('total','specular')} for k in all_arms}
    rmse={k:float(tools['total_rmse'](result,k)) for k in all_arms}
    ap.v2.v1.write(out/'merged-scores.json',result)
    ap.v2.v1.write(out/'summary.json',dict(criteria=summary,pooled_counts=totals,held_rmse=rmse))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    a=parser.parse_args()
    plan=ap.read(PLAN)
    require(str(a.output)==plan['output'] and len(os.sched_getaffinity(0))==4 and os.environ.get('CUDA_VISIBLE_DEVICES')=='',
            'Unexpected output or CPU affinity')
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==BASE,'Wrong source base')
    start=monotonic()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    anchor,_=ap.inputs()
    models,witness=load_models(anchor)
    prior,legacy,f,compat=controls()
    cfg=ap.read(ap.PROTOCOL)['gate27']
    a.output.mkdir()
    ap.v2.v1.write(a.output/'configuration.json',dict(base=BASE,plan=plan,geometry_criteria=cfg,
           source_sha256=ap.v2.v1.digest(Path(__file__)),plan_sha256=ap.v2.v1.digest(PLAN),encoder_witness=witness,
           archived_control_compatibility=compat))
    try:
        performance={}
        for name,model in models.items():
            with torch.no_grad():
                stability=ap.v2.v1.precision_and_gauge(model,ap.v2.v1.stress_cases())
            require(stability['gauge']['maximum']<=1e-10 and stability['fp32_normal']['p95']<=.035,
                    'Loaded encoder numerical stability differs')
            with patch.object(np,'math',math,create=True),patch.object(ap.analytic.base,'Moments',lambda:deepcopy(model).float()):
                timing=perf(sizes=(512,),fitted=deepcopy(model).float())['points'][512]
            performance[name]=dict(numerical=stability,runtime_512=timing)
        ap.v2.v1.write(a.output/'performance.json',performance)
        with patch.object(ap.analytic,'ARMS',ARMS):
            ap.decode(models,a.output,ap.read(ap.PROTOCOL),start+1770)
        append_and_score(a.output,prior,legacy,f,cfg)
        ap.v2.v1.write(a.output/'receipt.json',dict(seconds=monotonic()-start,completed=True,decoder_histories=18,
                          new_controls=0,teacher_directions=0,final_admission='unmeasured'))
    except BaseException as exc:
        ap.v2.v1.write(a.output/'failure.json',dict(error=repr(exc),seconds=monotonic()-start))
        raise


if __name__=='__main__':
    main()
