"""Training transport around the unchanged official NeRO Trainer.run."""
import ast
from contextlib import ExitStack,contextmanager
import hashlib
import inspect
import math
import multiprocessing
import os
from pathlib import Path
from shutil import copyfile
import signal
import sys
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks import bell_nero_gate29 as g
from infrastructure import bell_geometry_workers_v2 as workers
from infrastructure.g_checkpoint import identities,load_checked,optimizer_preflight,tensor_catalog
from infrastructure.signatures import require
from infrastructure.stage_sources import imported_sources

ACCESS = {role:{key:count for key in ('rgb','K','pose')}
          for role,count in (('train',122),('validation',1))}
LOSSES = ['nerf_render','eikonal','std','init_sdf_reg','occ']
CAMERA_OUTPUTS = ('origin','direction','near','far','human_pose')


def definitions(file,names,**globals_):
    """Import only standalone accepted adapters, leaving truth modules unimportable."""
    path=g.ROOT/file
    tree=ast.parse(path.read_text(),filename=str(path))
    selected=[n for n in tree.body if getattr(n,'name',None) in names]
    require(len(selected)==len(names),'Unexpected standalone acquisition definition')
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),'exec'),globals_)
    return SimpleNamespace(**{name:globals_[name] for name in names})


source='experiments/bell_geometry_gate10_train_v1.py'
native_adapters=definitions(source,{'Acquisition','own_checkpoint','state_sha'},
    contextmanager=contextmanager,Path=Path,g=SimpleNamespace(SEED=6033,item=g.item),require=require,
    hashlib=hashlib,math=math,identities=identities,load_checked=load_checked,
    optimizer_preflight=optimizer_preflight,tensor_catalog=tensor_catalog)
Acquisition,own_checkpoint,state_sha=(native_adapters.Acquisition,native_adapters.own_checkpoint,native_adapters.state_sha)
rays=definitions('audits/bell_calibration_e11.py',{'rays'},np=np).rays
boundaries=definitions('infrastructure/g_training.py',{'boundaries'},ast=ast,Path=Path,require=require).boundaries


class RGBOnly(Acquisition):
    def access(self,key,camera):
        require(key in ('rgb','K','pose'),'NeRO worker attempted depth/mask access')
        super().access(key,camera)


bind_method=definitions('scientific_variants/geometry_tensor_ide_v1.py',{'bind_method'},
    inspect=inspect,dedent=dedent,require=require).bind_method

adapter=definitions('experiments/prepare_nero_stage1_gate281.py',
    {'identity','validate_split','validate_rgb_root','validation_rgb_only','bind_acquisition'},
    np=np,Path=Path,sha256=hashlib.sha256,contextmanager=contextmanager,ExitStack=ExitStack,patch=patch,
    require=require,Acquisition=RGBOnly,
    calibration_sha=definitions('benchmarks/bell_geometry_gate10_v1.py',{'calibration_sha'},
        hashlib=hashlib,np=np).calibration_sha,
    bind_method=bind_method)


@contextmanager
def bind_human_coordinates(renderer):
    """Fix the broadcast write on the official class without editing its file."""
    original=renderer.get_human_coordinate_poses
    corrected=bind_method(original,[
        ('    Y = torch.zeros([1, 3]).expand(pn, 3)\n    Y[:, 2] = -1.0\n',
         '    Y = torch.zeros([1, 3])\n    Y[:, 2] = -1.0\n    Y = Y.expand(pn, 3)\n')])
    with patch.object(renderer,'get_human_coordinate_poses',corrected):
        yield original


def validate_worker(worker_id):
    import torch
    info=torch.utils.data.get_worker_info()
    require(info is not None and info.id==worker_id and info.num_workers==8 and
            not torch.cuda.is_initialized() and multiprocessing.get_start_method()=='spawn',
            'Official dummy loader worker differs')
    imported_sources(g.CODE_MOUNT)
    role='train' if info.dataset.is_train else 'validation'
    path=Path('/outputs/loader-workers')/f'{role}-{worker_id}.json'
    temp=path.with_suffix('.next')
    temp.unlink(missing_ok=True)
    g.write(temp,dict(role=role,worker=worker_id,pid=os.getpid(),cuda=False))
    temp.replace(path)


def ray_witness(network,cameras,split,torch):
    """Compare the pristine CPU half-pixel methods with independent camera algebra."""
    require(torch.tensor(0.).device.type=='cpu','CPU ray witness needs CPU factories')
    ids=[split['train'][0],split['train'][-1],split['validation'][0]]
    pixels=np.array([0,127,127*128,128**2-1,64*128+64,59*128+37],np.int64)
    result={}
    for camera in ids:
        pose,k=cameras[camera]
        info=dict(imgs=torch.zeros(1,3,128,128),poses=torch.from_numpy(pose)[None],Ks=torch.from_numpy(k)[None])
        with torch.no_grad():
            batch,poses,count,height,width=network._construct_ray_batch(info,device='cpu')
            require((count,height,width)==(128**2,128,128),'Official camera batch shape differs')
            got=network._process_ray_batch({name:v[pixels] for name,v in batch.items()},poses)
        expect=rays(pose,k,128,128)
        delta=[float(np.max(abs(x.detach().cpu().numpy()-v[pixels]))) for x,v in zip(got[:2],expect)]
        require(max(delta)<=2e-6 and all(bool(torch.isfinite(x).all()) for x in got)
                and set(batch)=={'dirs','rgbs','idxs'},'Official NeRO CPU camera prefix differs')
        result[camera]=dict(pixels=pixels.tolist(),max_origin=delta[0],max_direction=delta[1])
    return result


def batched_camera_witness(network,original,torch,policy):
    """Pair one full fitting-pose prefix with official single-pose prefixes."""
    info=network.train_imgs_info
    poses=network.train_poses
    camera_ids=list(map(str,network.train_ids))
    n=policy['fitting_pose_rows']
    pixels=policy['pixels']
    require(torch.tensor(0.).device.type=='cpu' and len(camera_ids)==n and len(set(camera_ids))==n and
            poses.shape==(n,3,4) and torch.equal(poses.cpu(),info['poses']),
            'Unexpected complete NeRO camera witness input')
    op_device=poses.device
    tf32=op_device.type=='cuda' and torch.backends.cuda.matmul.allow_tf32
    with torch.no_grad():
        batch,_,rows,h,w=network._construct_ray_batch(info,device='cpu')
        require((rows,h,w)==(policy['constructed_ray_rows'],128,128),'NeRO camera construction budget differs')
        indices=np.arange(n)[:,None]*(h*w)+np.asarray(pixels)
        selected={key:value[indices.ravel()].to(op_device) for key,value in batch.items()}
        del batch
        require(selected['idxs'].flatten().tolist()==np.repeat(np.arange(n),len(pixels)).tolist(),
                'NeRO camera witness does not cover the frozen fitting poses')
        try:
            if op_device.type=='cuda':
                torch.set_default_tensor_type('torch.cuda.FloatTensor')
            got=network._process_ray_batch(selected,poses)
            reference=[]
            with patch.object(type(network),'get_human_coordinate_poses',original):
                for i in range(n):
                    camera={k:v[i*len(pixels):(i+1)*len(pixels)] for k,v in selected.items()}
                    camera['idxs']=torch.zeros_like(camera['idxs'])
                    reference.append(network._process_ray_batch(camera,poses[i:i+1]))
            want=[torch.cat(parts) for parts in zip(*reference)]
        finally:
            if op_device.type=='cuda':
                torch.set_default_tensor_type('torch.FloatTensor')
    shape=[(indices.size,3)]*2+[(indices.size,1)]*2+[(indices.size,3,4)]
    require(len(got)==len(want)==len(shape) and all(
        a.shape==b.shape==s and a.device==b.device==op_device and a.dtype==b.dtype==torch.float32 and
        bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())
        for a,b,s in zip(got,want,shape)), 'Invalid NeRO camera prefix output')
    delta={key:float((a-b).abs().max().item()) for key,a,b in zip(CAMERA_OUTPUTS,got,want)}
    limits=policy['tf32_max_abs'] if tf32 else policy['fp32_max_abs']
    require(all(delta[k]<=limits[k] for k in CAMERA_OUTPUTS), 'NeRO batched camera discrepancy: '+str(delta))
    return dict(device=str(op_device),matmul_allow_tf32=tf32,camera_ids=camera_ids,pixels=pixels,
                constructed_ray_rows=rows,batched_calls=1,single_pose_calls=len(reference),
                prefix_ray_rows=2*indices.size,max_abs=delta)


def texture_witness(shader,torch):
    import nvdiffrast.torch as dr
    table=shader.FG_LUT
    indices=[(0,0),(32,199),(255,255)]
    uv=torch.tensor([[(x+.5)/256,(y+.5)/256] for x,y in indices],device=table.device).reshape(1,1,-1,2)
    with torch.no_grad():
        value=dr.texture(table,uv,filter_mode='linear',boundary_mode='clamp').reshape(-1,2)
        expect=torch.stack([table[0,y,x] for x,y in indices])
    maximum=float((value-expect).abs().max())
    require(table.shape==(1,256,256,2) and bool(torch.isfinite(value).all()) and maximum<=2e-6,
            'Pinned NeRO FG texture compatibility failed')
    return dict(points=len(indices),maximum_texel_error=maximum)


def loader_count(out,role):
    rows=[g.read(p) for p in (out/'loader-workers').glob(f'{role}-*.json')]
    require(sorted(v['worker'] for v in rows)==list(range(8)) and
            all(v['role']==role and not v['cuda'] for v in rows),'Incomplete spawned official loader')
    return rows


def adam_witness(saved,live,torch):
    require(saved['param_groups']==live['param_groups'] and saved['state'].keys()==live['state'].keys(),
            'Natural NeRO checkpoint optimizer mapping differs')
    for key,left in saved['state'].items():
        right=live['state'][key]
        require(left.keys()==right.keys() and all(torch.equal(value,right[name].detach().cpu())
                if torch.is_tensor(value) else value==right[name] for name,value in left.items()),
                'Natural NeRO checkpoint optimizer values differ')


def run(f,args,out,r,torch,budget,progress,original_human_coordinates):
    import yaml
    import nvdiffrast.torch.ops as ops
    from dataset import database,train_dataset
    from network import renderer,field
    from train import trainer as native

    plugin=ops._get_plugin()
    g.check(Path(plugin.__file__),f['jit_cache']['nvdiffrast_plugin/nvdiffrast_plugin.so'])
    require(renderer.AppShadingNetwork is field.AppShadingNetwork,'Foreign official appearance class')
    root=Path('/inputs/training')
    cameras=adapter.validate_rgb_root(root,f['rgb_files'],f['splits'],f['calibration_subset_sha256'])
    cfg=yaml.safe_load(g.check(g.CODE_MOUNT/g.CONFIG,f['mounted_official'][g.CONFIG]).read_text())
    cfg['dataset_dir']=str(root)
    raw_cfg=dict(cfg)
    workspace=out/'workspace'
    workspace.mkdir()
    (workspace/'assets').symlink_to(g.CODE_MOUNT/'assets',target_is_directory=True)
    (out/'loader-workers').mkdir()
    os.chdir(workspace)

    r.update(adam_returns=0,validation_calls=0,periodic_saves=0,best_saves=0,kept={},witnesses=[],
             final_slots={'train':0,'validation':0},ray_counts={'train':0,'validation':0})
    caps=f['work']

    class Trainer(native.Trainer):
        def _load_model(self):
            require(not Path(self.pth_fn).exists() and not Path(self.best_pth_fn).exists(),
                    'Official NeRO fresh-run checkpoint collision')
            return super()._load_model()

        def _save_model(self,step,best_para,save_fn=None):
            best=save_fn is not None
            key='best_saves' if best else 'periodic_saves'
            require(step==r['adam_returns'] and step%1000==0 and
                    r[key]<caps[key] and (not best or (save_fn==self.best_pth_fn and step%5000==0)),
                    'Official checkpoint cadence changed')
            super()._save_model(step,best_para,save_fn)
            r[key]+=1
            path=Path(self.best_pth_fn if best else self.pth_fn).resolve()
            item=g.item(path)
            if not best and step in g.KEEP:
                retained=out/f'model-step{step}.pth'
                copyfile(path,retained)
                r['kept'][str(step)]=g.item(retained)
                require(r['kept'][str(step)]==item,'Retained official checkpoint changed')
            if not best and step==1000:
                budget(first=True)
                r['checkpoint_window']=str(path)
                try:
                    artifact,loaded=own_checkpoint(path,1000,self.network,torch,self.optimizer,expected=item)
                    adam_witness(loaded['optimizer_state_dict'],self.optimizer.state_dict(),torch)
                finally:
                    del r['checkpoint_window']
                r['lifecycle_1000']=dict(checkpoint=artifact,native_validation_calls=r['validation_calls'],
                                          optimizer_and_weights_replayed=True,workers=loader_count(out,'train'),
                                          tensors=len(loaded['network_state_dict']))
                budget(first=True)
                signal.setitimer(signal.ITIMER_REAL,0)
            if not best and step==g.STEP:
                r['endpoint_checkpoint']=item
                r['endpoint_network_sha256']=state_sha(self.network.state_dict())
                r['endpoint_relative']=path.relative_to(out).as_posix()
            with (out/'checkpoint-events.jsonl').open('a') as stream:
                import json
                stream.write(json.dumps(dict(step=step,kind=key,artifact=item,best_PSNR=float(best_para)),allow_nan=False)+'\n')
            budget()
            progress()

    trainer=Trainer(cfg)
    fn=trainer.run.__func__.__code__
    first,sites=boundaries(g.CODE_MOUNT/'train/trainer.py')
    require(Path(fn.co_filename)==g.CODE_MOUNT/'train/trainer.py' and fn.co_firstlineno==first and
            sys.gettrace() is None,'Official Trainer.run dispatch differs')
    points={v:k for k,v in sites.items()}
    probes={1,2,1000,5000,15000,20001,30000,50000,100000,200000,g.STEP}
    owned={}
    before=None

    def initialize(acquisition):
        n=trainer.network
        tc,nc=trainer.cfg,n.cfg
        require(type(n) is renderer.NeROShapeRenderer and type(n.color_network) is field.AppShadingNetwork
                and trainer.train_network is n and not n.is_nerf and list(n.train_ids)==f['splits']['train']
                and n.test_ids==f['splits']['validation'] and acquisition.data_reads==ACCESS
                and acquisition.split_calls==2 and set(n.train_batch)=={'dirs','rgbs','idxs'}
                and set(n.train_imgs_info)==set(n.test_imgs_info)=={'imgs','Ks','poses'}
                and n.tbn==122*128**2 and nc['train_ray_num']==nc['test_ray_num']==512 and
                [nc[k] for k in ('n_samples','n_bg_samples','n_importance','up_sample_steps')]==[64,32,64,4]
                and nc['rgb_loss']=='charbonier' and nc['perturb']==1. and nc['apply_occ_loss']
                and nc['occ_loss_step']==20000 and nc['freeze_inv_s_step']==15000 and nc['anneal_end']==50000
                and not n.color_network.cfg['human_light'] and not n.color_network.cfg['sphere_direction']
                and nc['test_downsample_ratio'] and nc['downsample_ratio']==.25 and not nc['val_geometry']
                and (tc['random_seed'],tc['total_step'],tc['val_interval'],tc['save_interval'],tc['train_log_step'])
                ==(6033,g.STEP,5000,1000,20) and tc['loss']==LOSSES
                and [type(v) for v in trainer.train_losses]==[native.name2loss[k] for k in LOSSES]
                and len(trainer.val_set_list)==len(trainer.val_set_list[0])==1 and
                trainer.train_set.num_workers==8,'Official native model, split or loss dispatch differs')
        r0=trainer.lr_manager
        require(type(trainer.optimizer) is torch.optim.Adam and not trainer.optimizer.state and
                trainer.optimizer.defaults==dict(lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0,amsgrad=False)
                and len(trainer.optimizer.param_groups)==1 and type(r0) is native.name2lr_manager['warm_up_cos'] and
                (r0.warm_up_end,r0.end_iter,r0.learning_rate,r0.learning_rate_alpha)==(5000,g.STEP,5e-4,.05),
                'Official Adam or warmup/cosine differs')
        r.update(original_configuration=raw_cfg,effective_renderer=nc,effective_shader=n.color_network.cfg,
                 effective_losses=tc['loss'],initializer=state_sha(n.state_dict()),
                 optimizer_defaults=trainer.optimizer.defaults,scheduler=dict(vars(r0)),
                 cpu_camera_witness=ray_witness(n,cameras,f['splits'],torch),
                 FG_texture_witness=texture_witness(n.color_network,torch))
        r['batched_camera_witness']=batched_camera_witness(n,original_human_coordinates,torch,f['camera_witness'])

        core=n.render_core
        def count(rays_o,rays_d,z_vals,human_poses,*args,**kwargs):
            role='train' if kwargs['is_train'] else 'validation'
            count=len(rays_o)
            require(not kwargs['is_nerf'] and z_vals.shape==(count,160)
                    and count==512 and kwargs['step']==r['adam_returns']-(role=='validation'),
                    'Unplanned native NeRO render shape or step')
            r['ray_counts'][role]+=count
            r['final_slots'][role]+=z_vals.numel()
            require(r['ray_counts'][role]<=caps[role+'_rays'] and
                    r['final_slots'][role]<=caps[role+'_sample_slots'],'NeRO ray/sample cap exceeded')
            return core(rays_o,rays_d,z_vals,human_poses,*args,**kwargs)
        n.render_core=count

        validate=trainer.val_evaluator
        def validation(*args,**kwargs):
            k=args[3]+1
            require(k==r['adam_returns']==(r['validation_calls']+1)*5000,'Official validation cadence differs')
            metrics,value=validate(*args,**kwargs)
            require(math.isfinite(float(value)) and all(np.isfinite(v).all() for v in metrics.values()),
                    'Nonfinite official validation')
            r['validation_calls']+=1
            r['last_validation']=dict(step=k,camera='58',PSNR=float(value))
            return metrics,value
        trainer.val_evaluator=validation
        progress()

    def lifecycle_timeout(signum,frame):
        raise TimeoutError('The natural 1k NeRO lifecycle did not complete within its resource limit')

    with adapter.bind_acquisition(database,renderer,train_dataset,root,cameras,f['splits']) as acquisition, \
            patch.object(workers,'validate_worker',validate_worker), workers.spawned_loaders(native,r):
        def trace(frame,event,arg):
            nonlocal before
            if frame.f_code is not fn:
                return None
            if event!='line':
                return trace
            local=frame.f_locals
            for name in ('train_iter','pbar'):
                if name in local:
                    owned[name]=local[name]
            boundary=points.get(frame.f_lineno)
            if boundary=='initialized':
                initialize(acquisition)
            elif boundary=='iteration':
                step=local['step']
                require(step==r['adam_returns']<g.STEP and local['start_step']==0,'Official update order differs')
                if step==1000:
                    require(r.get('lifecycle_1000',{}).get('optimizer_and_weights_replayed') and
                            r['validation_calls']==0,'Natural 1k lifecycle or official validation cadence differs')
            elif boundary=='before_forward':
                require(local['train_data']=={'step':local['step']},'Official dummy loader exposed unexpected data')
            elif boundary=='before_backward':
                require(torch.is_tensor(local['loss']) and bool(torch.isfinite(local['loss']).item()),
                        'Nonfinite official training loss')
            elif boundary=='before_optimizer' and local['step']<2:
                before=state_sha(dict(trainer.network.named_parameters()))
            elif boundary=='after_optimizer':
                r['adam_returns']+=1
                k=r['adam_returns']
                if k in probes:
                    total={name:float(v.detach().mean().item()) for name,v in local['log_info'].items()
                           if name.startswith('loss')}
                    require(all(math.isfinite(v) for v in total.values()),'Nonfinite official loss components')
                    active=[p.grad for p in trainer.network.parameters() if p.grad is not None]
                    require(active and all(bool(torch.isfinite(v).all()) for v in active),'Nonfinite official gradient witness')
                    row=dict(step=k,learning_rate=float(local['lr']),loss=total,active_gradients=len(active))
                    if k<=2:
                        row['parameters_changed']=state_sha(dict(trainer.network.named_parameters()))!=before
                        require(row['parameters_changed']==(k==2),'Official Adam warm-up displacement differs')
                    r['witnesses'].append(row)
                    progress()
            return trace

        timer=f['resources']['first_checkpoint_seconds']-budget(first=True)
        original_alarm=signal.signal(signal.SIGALRM,lifecycle_timeout)
        try:
            signal.setitimer(signal.ITIMER_REAL,timer)
            sys.settrace(trace)
            trainer.run()
        finally:
            sys.settrace(None)
            signal.setitimer(signal.ITIMER_REAL,0)
            signal.signal(signal.SIGALRM,original_alarm)
            errors=[]
            for target,method in ((owned.get('train_iter'),'_shutdown_workers'),(owned.get('pbar'),'close'),
                                  (getattr(getattr(trainer,'logger',None),'writer',None),'close')):
                fn_cleanup=getattr(target,method,None)
                if callable(fn_cleanup):
                    try:
                        fn_cleanup()
                    except Exception as exc:
                        errors.append(str(exc))
            r.update(cleanup_errors=errors,data_access=acquisition.data_reads)
            torch.set_default_tensor_type('torch.FloatTensor')
            progress()
    require(not errors and not multiprocessing.active_children() and r['checkpoint_loads']==1
            and r['adam_returns']==g.STEP and r['validation_calls']==60 and r['periodic_saves']==300
            and set(r['kept'])==set(map(str,g.KEEP))
            and r['ray_counts']=={key:caps[key+'_rays'] for key in ('train','validation')}
            and r['final_slots']=={key:caps[key+'_sample_slots'] for key in ('train','validation')},
            'Incomplete official native training/work/worker ledger')
    r['validation_workers']=loader_count(out,'validation')
