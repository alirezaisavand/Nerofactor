"""Six shared material parameters with the accepted native Beckmann shader."""
import json
from types import SimpleNamespace

import numpy as np

from benchmarks.bell_dense_known_l2_v1 import index_batches
from experiments.donut_material_recovery_v1 import training_objective
from infrastructure.signatures import require

ARMS=('D9','Physical')
INITIAL=(.52,.48)
BOUNDS=(.04,1.)
SEED=6033
STEPS=10000
BATCH=512
VALIDATION_STEPS=(0,2000,4000,6000,8000,10000)
DRAW_COUNT=8
TRAIN_TAPE=603300000
EVAL_TAPE=1600000
KEYS=('position','normals','outgoing','axis','linear_rgb')


def width_coordinates(torch, like):
    from scientific_variants.donut_tensor_d8 import MID, SPAN

    widths=like.new_tensor(INITIAL)
    y=(widths.square()-MID)/SPAN
    z=y/(1-y.square()).sqrt()
    scale=SPAN*(1-y.square()).pow(1.5)/(2*widths)
    return widths,z,scale


def material(torch, raw, arm):
    from scientific_variants.donut_tensor_d8 import MID, SPAN

    initial,origin,scale=width_coordinates(torch,raw)
    if arm=='D9':
        z=origin+raw[:2]
        w=(MID+SPAN*(z/torch.sqrt(1+z.square()))).sqrt()
    else:
        w=initial+scale*raw[:2]
    return w,raw[2:5].sigmoid(),raw[5:6].sigmoid()


def project(torch,raw,arm):
    # Keep widths associated with their original (ordered) authored axes.
    # At a crossing the isotonic projection pools the two coordinates.
    with torch.no_grad():
        initial,origin,scale=width_coordinates(torch,raw)
        if arm=='D9':
            z=origin+raw[:2]
            raw[:2].copy_(torch.where(z[0]<z[1],z.mean(),z)-origin)
        else:
            w=(initial+scale*raw[:2]).clamp(*BOUNDS)
            raw[:2].copy_((torch.where(w[0]<w[1],w.mean(),w)-initial)/scale)


def shade(torch,shader,data,raw,arm,seed,training):
    from scientific_variants.donut_tensor_d8 import chart_q, frame

    p,n,o,axis,_=(data[k] for k in KEYS)
    w,color,metal=material(torch,raw,arm)
    color,metal=color.to(p),metal.to(p)
    basis=frame(n)
    widths=w.expand(len(n),2)
    Q=chart_q(widths[:,0:1],widths[:,1:2],axis,basis)
    shader.scalar_material=lambda points:(color.expand(len(points),3),metal.expand(len(points),1))
    return shader.shade_tensor(p,n,o,Q,basis,*shader.scalar_material(p),seed,training)


def loss_terms(shader,renderer,data,out):
    photo=renderer.compute_rgb_loss(SimpleNamespace(cfg={'rgb_loss':'charbonier'}),
                                    out['linear_rgb'],data['linear_rgb']).mean()
    scalar,energy,spec=shader.regularize_tensor(data['position'],data['normals'],out)
    prior=(scalar+energy+spec).mean()
    white=renderer.compute_diffuse_light_regularization(
        SimpleNamespace(cfg={'reg_diffuse_light_lambda':.01}),out['diffuse_light']).mean()
    return dict(photo=photo,scalar=scalar.mean(),energy=energy,specular=spec,white=white,
                objective=training_objective(photo,prior,white,include_diffuse_white=True))


def run_arm(torch, shader, renderer, fit, val, arm, root, audit, charge,
            *, steps=STEPS, batch=BATCH, evaluations=VALIDATION_STEPS):
    from train.lr_common_manager import WarmUpCosLR

    raw=torch.nn.Parameter(fit['position'].new_zeros(6,dtype=torch.float64))
    schedule=WarmUpCosLR(dict(end_warm=1000,end_iter=100000))
    optimizer=schedule.construct_optimizer(torch.optim.Adam,SimpleNamespace(parameters=lambda:[raw]))
    fields=[]
    gpu=fit['position'].is_cuda

    def validate(step):
        with torch.no_grad(),torch.random.fork_rng(devices=[0] if gpu else []):
            w,c,m=material(torch,raw,arm)
            draws=[]
            for draw in range(DRAW_COUNT):
                seed=805000+draw
                torch.manual_seed(seed)
                charge(len(val['position']))
                draws.append(shade(torch,shader,val,raw,arm,EVAL_TAPE+seed,False)['linear_rgb'].cpu().numpy())
            values=np.stack(draws)
        prediction=values.mean(0)
        fields.append(dict(step=step,widths=w.tolist(),color=c.tolist(),metallic=float(m[0]),
                           validation_RMSE=float(np.sqrt(np.mean((prediction-val['linear_rgb'].cpu().numpy())**2))),
                           validation_SE_RMS=float(np.sqrt(np.mean(values.var(0,ddof=1))/DRAW_COUNT))))
        with (root/f'validation-{step:05d}.npz').open('xb') as stream:
            np.savez_compressed(stream,rgb=values,raw=raw.detach().cpu().numpy())

    torch.manual_seed(SEED)
    with (root/'training.jsonl').open('x') as log, (root/'photometric-indices.u32le').open('xb') as indices:
        for step,rows in enumerate(index_batches(len(fit['position']),SEED,steps,batch)):
            if step in evaluations:
                validate(step)
            indices.write(rows.astype('<u4',copy=False).tobytes())
            index=torch.as_tensor(rows,device=raw.device,dtype=torch.int64)
            data={k:v.index_select(0,index) for k,v in fit.items()}
            optimizer.zero_grad()
            lr=schedule(optimizer,step)
            with audit.step(step,torch):
                charge(len(rows))
                out=shade(torch,shader,data,raw,arm,TRAIN_TAPE+step,True)
                terms=loss_terms(shader,renderer,data,out)
            terms['objective'].backward()
            require(bool(torch.isfinite(raw.grad).all()),'Nonfinite uniform material gradient')
            gradient=raw.grad.detach().cpu().tolist()
            torch.nn.utils.clip_grad_norm_([raw],.7)
            optimizer.step()
            project(torch,raw,arm)
            with torch.no_grad():
                w,c,m=material(torch,raw,arm)
                require(bool(torch.isfinite(raw).all()) and float(w[1])<=float(w[0])+1e-14
                        and float(w[0])<=1+1e-14 and float(w[1])>=.04-1e-14,'Invalid uniform material step')
                log.write(json.dumps(dict(step=step+1,lr=lr,raw=raw.tolist(),widths=w.tolist(),
                    color=c.tolist(),metallic=float(m[0]),gradient=gradient,
                    **{k:float(v.detach()) for k,v in terms.items()}),allow_nan=False)+'\n')
        if steps in evaluations:
            validate(steps)
    return fields
