"""Temporary robust tangent-pair regularization on the native T-A SDF."""
import json
import math
from types import MethodType
from unittest.mock import patch

from experiments import smoothcylinder_normal_train as screen
from infrastructure.signatures import require

START,END,PEAK=1000,20000,.001
RAY_STRIDE=8
BATCH_RAYS=512
H=.005
SCALE=.10
MASS_MIN=.10
ANCHOR_SDF=.020
PAIR_SDF=.005
GRAD_MIN=.10
PROBE_EVERY=250
ACTIVE=END-START
ANCHORS=BATCH_RAYS//RAY_STRIDE
WORK=dict(active_updates=ACTIVE,scheduled_rays=ACTIVE*ANCHORS,
          additional_sdf_points=ACTIVE*ANCHORS*4,additional_gradient_points=ACTIVE*ANCHORS*4)


def policy():
    return dict(start=START,end=END,peak=PEAK,decay='cosine',ray_stride=RAY_STRIDE,
                tangent_offset=H,robust_chord_scale=SCALE,minimum_inner_mass=MASS_MIN,
                maximum_anchor_abs_sdf=ANCHOR_SDF,maximum_probe_abs_sdf=PAIR_SDF,
                minimum_gradient_norm=GRAD_MIN,probe_every=PROBE_EVERY,work=WORK)


def weight(step):
    if START<=step<END:
        return .5*PEAK*(1+math.cos(math.pi*(step-START)/(END-START)))
    return 0.


def tangent_pairs(torch,x,g,sdf):
    """One detached Newton recentering and two orthonormal symmetric offsets."""
    unit=torch.nn.functional.normalize(g,dim=-1,eps=1e-6)
    basis=torch.nn.functional.one_hot(unit.abs().argmin(-1),3).to(unit)
    u=torch.nn.functional.normalize(torch.cross(unit,basis,dim=-1),dim=-1,eps=1e-6)
    v=torch.cross(unit,u,dim=-1)
    center=x-sdf[:,None]*g/g.square().sum(-1,keepdim=True).clamp_min(GRAD_MIN**2)
    offsets=torch.stack((u,-u,v,-v),dim=1)
    return center[:,None,:]+H*offsets


def pair_loss(torch,gradients,values,points):
    """Geman–McClure on squared signed unit-normal chord distances."""
    n=torch.nn.functional.normalize(gradients,dim=-1,eps=1e-6).reshape(-1,2,2,3)
    chord2=(n[:,:,0]-n[:,:,1]).square().sum(-1)
    with torch.no_grad():
        valid=(values.reshape(-1,2,2).abs()<=PAIR_SDF)
        valid &= torch.linalg.norm(gradients,dim=-1).reshape(-1,2,2)>=GRAD_MIN
        valid &= torch.linalg.norm(points,dim=-1).reshape(-1,2,2)<=1.
        valid=valid.all(-1)
    rho=chord2/(chord2+SCALE**2)
    return (rho*valid).sum()/valid.sum().clamp_min(1),valid,chord2


def regularize(torch,sdf_fn,points,inner,weights,sdf,gradient,step):
    """Use the native samples and only query four nearby positions per selected ray."""
    zero=weights.new_zeros(())
    empty=dict(anchors=0,points=0,pairs=0,outlier_pairs=0,mean_chord2=0.)
    if gradient is None:
        return zero,empty
    with torch.no_grad():
        rr=torch.arange(step%RAY_STRIDE,points.shape[0],RAY_STRIDE,device=points.device)
        support=weights.detach()*inner
        jj=support[rr].argmax(-1)
        # Invert the native boolean gather without recomputing base SDF values.
        keys=inner.flatten().cumsum(0).reshape(inner.shape)-1
        select=inner[rr,jj]&(support[rr].sum(-1)>=MASS_MIN)
        lookup=keys[rr,jj][select]
        center=points[rr,jj][select]
        grad=gradient[lookup]
        value=sdf[lookup]
        eligible=(value.abs()<=ANCHOR_SDF)&(torch.linalg.norm(grad,dim=-1)>=GRAD_MIN)
        anchors=center[eligible]
        if len(anchors)==0:
            return zero,empty
        queries=tangent_pairs(torch,anchors,grad[eligible],value[eligible])
        finite=torch.isfinite(queries).all(-1).all(-1)
        queries=queries[finite]
    n=len(queries)
    if n==0:
        return zero,empty
    query=queries.reshape(-1,3).requires_grad_(True)
    values=sdf_fn(query)
    g,=torch.autograd.grad(values,query,grad_outputs=torch.ones_like(values),
                           create_graph=True,retain_graph=True)
    loss,valid,chord2=pair_loss(torch,g,values,query)
    witness=None
    if (step-START)%PROBE_EVERY==0 or step==END-1:
        with torch.no_grad():
            counted=int(valid.sum())
            witness=dict(anchors=n,points=len(query),pairs=counted,
                         outlier_pairs=int((valid&(chord2>SCALE**2)).sum()),
                         mean_chord2=float((chord2*valid).sum()/max(1,counted)))
    return loss,dict(anchors=n,points=len(query),witness=witness)


def render_binding(render,torch,apply):
    return screen.sphere.parent.bind_method(render,[
        ('    outer_mask = ~inner_mask','    outer_mask = ~inner_mask\n    saved_gradient, saved_sdf = None, None'),
        ('        sampled_color[inner_mask], occ_info = self.color_network',
         '        saved_gradient, saved_sdf = gradients, sdf\n        sampled_color[inner_mask], occ_info = self.color_network'),
        ('    if not is_train:\n        outputs.update(self.compute_validation_info',
         "    if is_train and weight(step)>0:\n"
         "        outputs['intrinsic_normal'] = apply(self.sdf_network.sdf,points,inner_mask,weights,\n"
         "                                           saved_sdf,saved_gradient,step)\n"
         '    if not is_train:\n        outputs.update(self.compute_validation_info'),
    ],torch=torch,weight=weight,apply=apply)


def install(trainer,out,r,f,args,torch):
    from network import renderer
    n=trainer.network
    expected=f['control']
    require(r['common_geometry_initializer']==expected['geometry_initializer']
            and screen.sphere.parent.state_sha(n.state_dict())==expected['initializer'],
            'Historical T-A initializer mismatch')
    require(f['intrinsic']==policy(),'Detached intrinsic loss definition')
    stats=r['intrinsic']=dict(active_updates=0,scheduled_rays=0,additional_sdf_points=0,
                              additional_gradient_points=0,nonempty_updates=0,observed_probe_pairs=0)

    def apply(sdf_fn,points,inner,weights,sdf,gradient,step):
        loss,record=regularize(torch,sdf_fn,points,inner,weights,sdf,gradient,step)
        stats['active_updates']+=1
        stats['scheduled_rays']+=ANCHORS
        stats['additional_sdf_points']+=record['points']
        stats['additional_gradient_points']+=record['points']
        stats['nonempty_updates']+=int(record['points']>0)
        require(all(stats[k]<=v for k,v in WORK.items()),'Extra intrinsic workload ceiling')
        if (step-START)%PROBE_EVERY==0 or step==END-1:
            witness=record.get('witness',record)
            stats['observed_probe_pairs']+=witness['pairs']
            with (out/'intrinsic.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=step,weight=weight(step),loss=float(loss.detach()),**witness),
                                        allow_nan=False)+'\n')
        return loss

    n.render_core=MethodType(render_binding(renderer.NeROShapeRenderer.render_core,torch,apply),n)

    def objective(outputs,dataset,step):
        return {'loss_intrinsic_normal':weight(step)*outputs['intrinsic_normal']} if weight(step)>0 else {}
    trainer.train_losses=[*trainer.train_losses,objective]


def generated():
    require(START==screen.START,'Historical 1k-prefix hook is detached')
    with patch.object(screen,'install',install):
        return screen.generated()


def train(f,args,out,report,torch,budget,progress,original):
    with screen.parent.shader(f,args.arm):
        generated()(f,args,out,report,torch,budget,progress,original)
    stats=report['intrinsic']
    require(stats['active_updates']==ACTIVE and stats['scheduled_rays']==WORK['scheduled_rays']
            and stats['observed_probe_pairs']>0
            and 0<stats['additional_sdf_points']==stats['additional_gradient_points']<=WORK['additional_sdf_points'],
            'Incomplete intrinsic loss ledger')
