"""Orientation-only hook for the archived mask-free T-A renderer."""
import json
import math
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments import run_smoothcylinder_transfer as parent, sphere_nero as sphere
from infrastructure.signatures import require

STOP=50000
STEPS=(5000,15000,30000,50000)
KEEP=(1000,*STEPS[:-1])
START,END,PEAK=1000,20000,.005
MASS_MIN=.10
COHERENCE_MIN=.20
FACING_MIN=.20
PROBE_EVERY=250
TARGET=Path('/inputs/orientation')


class ScreenComplete(Exception):
    pass


def weight(step):
    if START<=step<END:
        return .5*PEAK*(1+math.cos(math.pi*(step-START)/(END-START)))
    return 0.


def moment(torch,gradients,inner,weights):
    detached=weights.detach()*inner
    field=weights.new_zeros((*weights.shape,3))
    if gradients is not None:
        field[inner]=torch.nn.functional.normalize(gradients,dim=-1,eps=1e-4)
    return (field*detached[...,None]).sum(dim=1),detached.sum(dim=1)


def angular(torch,vector,mass,target,valid):
    length=torch.linalg.norm(vector,dim=-1)
    eligible=valid&(mass>=MASS_MIN)&(length.detach()>=COHERENCE_MIN*mass)
    cosine=(vector*target).sum(-1)/length.clamp_min(1e-4)
    loss=((1-cosine.clamp(-1,1))*eligible).sum()/eligible.sum().clamp_min(1)
    return loss,eligible


def pixels(torch,dirs,camera,K):
    xy=torch.bmm(K[camera],dirs.unsqueeze(-1)).squeeze(-1)
    centers=xy[:,:2]/xy[:,2:]
    col,row=(centers-.5).round().long().T
    size=sphere.W
    require(bool(((col>=0)&(col<size)&(row>=0)&(row<size)).all())
            and bool(((centers-(torch.stack((col,row),dim=1)+.5)).abs()<=.002).all()),
            'Smoothcylinder target pixel misregistration')
    return row*size+col


def render_binding(render,torch):
    return sphere.parent.bind_method(render,[
        ('    outer_mask = ~inner_mask','    outer_mask = ~inner_mask\n    saved_gradient = None'),
        ('        sampled_color[inner_mask], occ_info = self.color_network',
         '        saved_gradient = gradients\n        sampled_color[inner_mask], occ_info = self.color_network'),
        ('    if not is_train:\n        outputs.update(self.compute_validation_info',
         "    if is_train and weight(step)>0:\n        outputs['orientation_moment'] = moment(torch,saved_gradient,inner_mask,weights)\n"
         '    if not is_train:\n        outputs.update(self.compute_validation_info'),
    ],torch=torch,weight=weight,moment=moment)


def install(trainer,out,r,f,args,torch):
    from network import renderer
    from benchmarks.bell_nero_gate29 import read,check,item

    n=trainer.network
    expected=f['control']['initializer']
    require(r['common_geometry_initializer']==f['control']['geometry_initializer']
            and sphere.parent.state_sha(n.state_dict())==expected,'Historical T-A initializer mismatch')
    target=read(TARGET/'targets.json')
    require(target['identity']==dict(commit=args.commit,freeze_sha256=args.freeze_sha256,
                                    authorization_sha256=args.authorization_sha256)
            and target['admitted'] is True and target['cameras']==list(n.train_ids)
            and target['raster']==[sphere.W,sphere.W]
            and tuple(n.train_imgs_info['imgs'].shape[-2:])==(sphere.W,sphere.W)
            and {x.name for x in TARGET.iterdir()}=={'targets.json','targets.npy'},
            'Detached fitting-only normal seal')
    data=np.load(check(TARGET/'targets.npy',target['file']),mmap_mode='r',allow_pickle=False)
    require(data.shape==(len(n.train_ids),sphere.W**2,4) and data.dtype==np.float32,'Unexpected target layout')
    K=n.train_imgs_info['Ks']
    pose=n.train_poses[:,:,:3].detach().cuda()
    stats=r['orientation']=dict(steps=0,rays=0,eligible=0,target_manifest=item(TARGET/'targets.json'))

    n.render_core=MethodType(render_binding(renderer.NeROShapeRenderer.render_core,torch),n)
    original=n.train_step

    def guided(step):
        if weight(step)==0.:
            return original(step)
        start=n.train_batch_i
        sl=slice(start,start+n.cfg['train_ray_num'])
        camera=n.train_batch['idxs'][sl,0]
        dirs=n.train_batch['dirs'][sl]
        raw=torch.from_numpy(data[camera.numpy(),pixels(torch,dirs,camera,K).numpy()]).cuda()
        optical=-raw[:,:3]
        unit=torch.nn.functional.normalize(dirs.cuda(),dim=-1)
        valid=(raw[:,3]>.5)&((optical*-unit).sum(-1)>=FACING_MIN)
        target=torch.bmm(optical.unsqueeze(1),pose[camera.cuda()]).squeeze(1)
        output=original(step)
        vector,mass=output.pop('orientation_moment')
        loss,eligible=angular(torch,vector,mass,target,valid)
        output['orientation_loss']=loss
        stats['steps']+=1
        stats['rays']+=len(raw)
        count=int(eligible.sum())
        stats['eligible']+=count
        if (step-START)%PROBE_EVERY==0 or step==END-1:
            with (out/'orientation.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=step,weight=weight(step),eligible=count,
                    facing_valid=int(valid.sum()),loss=float(loss.detach()),mean_inner_mass=float(mass.mean())),
                    allow_nan=False)+'\n')
        return output

    n.train_step=guided
    def objective(outputs,dataset,step):
        return {'loss_orientation':weight(step)*outputs['orientation_loss']} if weight(step)>0 else {}
    trainer.train_losses=[*trainer.train_losses,objective]


def generated():
    binder=sphere.parent.bind_method
    def adapt(fn,changes,**ns):
        if fn is sphere.parent.run:
            changes.extend([
                ("if not best and step==g.STEP:","if not best and step==STOP:"),
                ("        r['batched_camera_witness']=", "        install(trainer,out,r,f,args,torch)\n        r['batched_camera_witness']="),
                ("                step=local['step']\n", "                step=local['step']\n"
                 "                if step==STOP:\n                    raise ScreenComplete\n"
                 "                if step==START:\n"
                 "                    require(r['retained_network_sha256']['1000']==f['control']['prefix_network'],\n"
                 "                            'Historical T-A 1k state mismatch before normal intervention')\n"),
                ('            trainer.run()', '            try:\n                trainer.run()\n            except ScreenComplete:\n                pass'),
                ("r['adam_returns']==g.STEP and r['validation_calls']==60 and r['periodic_saves']==300",
                 "r['adam_returns']==STOP and r['validation_calls']==10 and r['periodic_saves']==50"),
            ])
            ns['g']=SimpleNamespace(**{**vars(ns['g']),'KEEP':KEEP})
            ns.update(STOP=STOP,START=START,install=install,ScreenComplete=ScreenComplete)
        return binder(fn,changes,**ns)
    with patch.object(sphere.parent,'bind_method',adapt):
        return parent.generated_train('T-A')


def train(f,args,out,r,torch,budget,progress,original):
    with parent.shader(f,args.arm):
        generated()(f,args,out,r,torch,budget,progress,original)
    w=r['orientation']
    require(w['steps']==END-START and w['rays']==(END-START)*512 and w['eligible']>0,
            'Incomplete orientation coverage ledger')
