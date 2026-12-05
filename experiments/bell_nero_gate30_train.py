"""Preserve official Stage II Trainer.run and attach work and support witnesses."""
from contextlib import ExitStack
import math
import multiprocessing
import os
from pathlib import Path
from shutil import copyfile
import signal
import sys
from unittest.mock import patch

import numpy as np

from benchmarks import bell_nero_gate30 as g
from experiments.bell_nero_gate29_train import (
    ACCESS, RGBOnly, adam_witness, adapter, bind_method, boundaries, loader_count, own_checkpoint, rays,
    state_sha, validate_worker, workers,
)
from infrastructure.signatures import require

MESH=Path('/inputs/mesh.ply')


def material_camera_method(original):
    return bind_method(original,[
        ("    Y = torch.zeros([1, 3], device='cpu').expand(pn, 3)\n    Y[:, 2] = -1.0\n",
         "    Y = torch.zeros([1, 3], device='cpu')\n    Y[:, 2] = -1.0\n    Y = Y.expand(pn, 3)\n"),
    ])


def load_mesh(model,f):
    """Inspect the actual arrays received by Open3D and the winding used by NeRO."""
    v=np.asarray(model.mesh.vertices)
    t=np.asarray(model.mesh.triangles)
    require(v.shape==(f['mesh']['vertices'],3) and t.shape==(f['mesh']['selected_faces'],3)
            and np.isfinite(v).all() and (t>=0).all() and (t<len(v)).all(),'Native Open3D mesh inventory differs')
    # The PLY was generated from the official float32 arrays. Prove that import
    # preserves vertex and face data without mounting the source mesh.
    require(state_mesh_sha(v,t)==f['mesh']['native_arrays_sha256'],'Open3D changed vertex/index array bytes')


def state_mesh_sha(vertices,faces):
    from hashlib import sha256
    h=sha256()
    for a,dtype in ((vertices,'<f4'),(faces,'<i4')):
        h.update(np.ascontiguousarray(a,dtype=dtype).tobytes())
    return h.hexdigest()


def mesh_probe(model,torch,points):
    """Use existing native hits and verify sign against independent triangle intersections."""
    from benchmarks.bell_geometry_e11 import intersect
    vertices=np.asarray(model.mesh.vertices,dtype=np.float32)
    faces=np.asarray(model.mesh.triangles,dtype=np.int32)
    positions,normals,depth,hit,origins,directions=points
    # First/last hit and miss from each end of the ordered multiview tape.
    groups=np.array_split(np.arange(len(hit)),2)
    selected=[]
    for group in groups:
        for mask in (hit,~hit):
            ids=group[mask[group]]
            require(len(ids)>0,'Missing native hit/miss witness stratum')
            selected.extend([int(ids[0]),int(ids[-1])])
    errors=[]
    for idx in selected:
        expected=intersect(origins[idx].numpy(),directions[idx].numpy(),vertices,faces)
        if expected is None or expected['depth']>=10:
            require(not bool(hit[idx]),'Native first-hit witness returned false foreground')
            continue
        require(bool(hit[idx]),'Native first-hit witness lost foreground')
        delta=float(abs(float(depth[idx])-expected['depth']))
        sign=float(-np.dot(normals[idx].numpy(),expected['raw_normal']))
        # Production convention retains NeRO's sign flip. Edge ties can have
        # distinct face normals. Distance remains an invariant in both cases.
        require(delta<=2e-4 and (sign>=1-2e-4 or expected['barycentric_minimum']<2e-5),
                'Native nearest-hit depth or signed normal differs')
        errors.append(dict(index=idx,depth_abs=delta,negative_winding_alignment=sign,
                           position_abs=float(np.max(abs(positions[idx].numpy()-expected['position'])))))
        require(errors[-1]['position_abs']<=2e-4,'Native closest-hit position differs')
    return dict(indices=selected,foreground=errors)


def run(f,args,out,r,torch,charge,persist,elapsed,original_camera):
    import yaml
    import nvdiffrast.torch.ops as ops
    from dataset import database, train_dataset
    from network import renderer, field
    from train import trainer as official

    plugin=ops._get_plugin()
    g.check(Path(plugin.__file__),f['jit_cache']['nvdiffrast_plugin/nvdiffrast_plugin.so'])
    require(renderer.MCShadingNetwork is field.MCShadingNetwork,'Foreign Stage II material class')
    root=Path('/inputs/training')
    cameras=adapter.validate_rgb_root(root,f['rgb_files'],f['splits'],f['calibration_subset_sha256'])
    mesh=g.check(MESH,f['mesh']['selected'])
    cfg=yaml.safe_load(g.check(g.parent.CODE_MOUNT/g.CONFIG,f['mounted_official'][g.CONFIG]).read_text())
    cfg.update(dataset_dir=str(root),mesh=str(mesh))
    r['configuration']=cfg
    work=out/'workspace'
    work.mkdir()
    (out/'loader-workers').mkdir()
    os.chdir(work)

    cls=renderer.NeROMaterialRenderer
    construct,trace_batch,trace,shade,train_step=(
        cls._construct_ray_batch,cls.trace_in_batch,cls.trace,cls.shade,cls.train_step)
    fitting_trace=None
    primary=False
    role='train'
    pool=None
    r.update(updates=0,validation=[],checkpoints={},periodic_saves=0,best_saves=0,probes=[])

    def traced(self,origins,directions):
        if not primary:
            charge(role+'_shadow_slots',len(origins))
        result=trace(self,origins,directions)
        if not primary and role=='train' and r['updates']<2:
            require(torch.isfinite(result[2]).all().item(),'Nonfinite native incident-ray depth')
            r.setdefault('first_native_incident',[]).append(dict(slots=len(origins),inner_hits=int(result[3].sum())))
        return result

    def tracing_batch(self,origins,directions,*a,**kw):
        nonlocal fitting_trace,primary
        charge(role+'_primary_rays',len(origins))
        primary=True
        try:
            returned=trace_batch(self,origins,directions,*a,**kw)
        finally:
            primary=False
        if role=='train':
            require(fitting_trace is None,'Repeated fitting-ray construction')
            fitting_trace=(*returned,origins,directions)
        return returned

    def construct_indexed(self,info,device='cpu',is_train=True):
        nonlocal pool,fitting_trace
        batch=construct(self,info,device,is_train)
        if is_train:
            require(pool is None and fitting_trace is not None,'Unexpected fitting support')
            load_mesh(self,f)
            p,n,d,hit,o,wi=fitting_trace
            hit=hit.reshape(-1)
            require(hit.dtype==torch.bool and hit.numel()==122*128**2 and torch.isfinite(p[hit]).all().item()
                    and torch.isfinite(d).all().item() and (n[hit].norm(dim=-1)-1).abs().max().item()<=2e-6,
                    'Invalid Stage II native fitting hits')
            # Reuse the rays the native full-camera batch already constructed.
            # The camera-only check casts no extra closest-hit rays.
            charge('camera_pose_pairs',122)
            px=np.asarray(f['camera_pixels'])
            charge('camera_prefix_rows',122*len(px))
            errors=[]
            for j,c in enumerate(f['splits']['train']):
                expected=rays(*cameras[c],128,128)
                sel=j*(128**2)+px
                errors.append([float(np.max(abs(value[sel].numpy()-ref[px]))) for value,ref in zip((o,wi),expected)])
            poses=info['poses']
            batched=self.get_human_coordinate_poses(poses)
            single=torch.cat([original_camera(self,x[None]) for x in poses])
            errors=np.asarray(errors)
            hdelta=float((batched-single).abs().max())
            require((errors<=2e-6).all() and hdelta<=2e-6,'Full native camera batch differs')
            r['native_camera_witness']=dict(cameras=len(errors),pixels=px.tolist(),ray_max_abs=errors.max(0).tolist(),
                                             human_pose_max_abs=hdelta)
            charge('cpu_primary_witness_rays',8)
            r['primary_witness']=mesh_probe(self,torch,(p,n,d,hit,o,wi))
            pool=np.flatnonzero(hit.numpy()).astype('<u4')
            require(len(pool)>512 and len(batch['rgb'])==len(pool),'Native fitting membership differs')
            # The untouched native shuffle indexes all batch arrays with its own
            # sampled permutation, including this numeric observer column.
            batch['evidence_pixel']=torch.from_numpy(pool.astype(np.int64))
            np.save(out/'fit-pixels.npy',pool,allow_pickle=False)
            r['fitting_points']=len(pool)
            r['fitting_hits_by_camera']={c:int(v) for c,v in zip(f['splits']['train'],
                np.bincount(pool//(128**2),minlength=122))}
            fitting_trace=None
        return batch

    def shaded(self,pts,*a,**kw):
        charge(role+'_shader_calls',1)
        charge(role+'_shaded_points',len(pts))
        return shade(self,pts,*a,**kw)

    def ledger(self,step):
        start=self.train_batch_i
        ids=self.train_batch['evidence_pixel'][start:start+512].numpy().astype('<u4')
        require(len(ids)==512 and step==r['updates'],'Unexpected Stage II exposure')
        stream.write(ids.tobytes())
        return train_step(self,step)

    class Trainer(official.Trainer):
        def _load_model(self):
            require(not Path(self.pth_fn).exists() and not Path(self.best_pth_fn).exists(),'Stage II must start fresh')
            return super()._load_model()

        def _save_model(self,step,best_para,save_fn=None):
            require(step==r['updates'] and step%500==0,'Foreign Stage II save cadence')
            key='best_saves' if save_fn is not None else 'periodic_saves'
            charge(key,1)
            super()._save_model(step,best_para,save_fn)
            r[key]+=1
            if save_fn is None and step in (1000,*g.ENDPOINTS):
                path=Path(self.pth_fn).resolve()
                kept=out/f'model-step{step}.pth'
                copyfile(path,kept)
                identity=g.item(path)
                require(g.item(kept)==identity,'Owned Stage II copy differs')
                if step==1000:
                    require(elapsed()<f['resources']['first_checkpoint_seconds'],'Stage II lifecycle timeout')
                    r['checkpoint_window']=str(path)
                    try:
                        _,loaded=own_checkpoint(path,1000,self.network,torch,self.optimizer,expected=identity)
                        adam_witness(loaded['optimizer_state_dict'],self.optimizer.state_dict(),torch)
                    finally:
                        del r['checkpoint_window']
                    r['lifecycle_1000']=dict(checkpoint=identity,workers=loader_count(out,'train'),
                                               optimizer_and_weights_replayed=True,tensors=len(loaded['network_state_dict']))
                    signal.setitimer(signal.ITIMER_REAL,0)
                r['checkpoints'][str(step)]=dict(identity=identity,network_sha256=state_sha(self.network.state_dict()))
            stream.flush()
            persist()

    def initialize():
        model=t.network
        net=model.shader_network
        require(type(model) is cls and type(net) is field.MCShadingNetwork and t.train_network is model
                and not model.is_nerf and model.tbn==r['fitting_points'] and list(model.train_ids)==f['splits']['train']
                and model.test_ids==['58'] and acquisition.data_reads==ACCESS and acquisition.split_calls==2
                and t.train_set.num_workers==8 and [len(x) for x in t.val_set_list]==[1]
                and t.cfg['random_seed']==f['seed']
                and tuple(t.cfg[k] for k in ('total_step','val_interval','save_interval','train_log_step'))==(100000,5000,500,10)
                and t.cfg['loss']==['nerf_render','mat_reg'] and t.cfg['val_metric']==['mat_render']
                and model.cfg['train_ray_num']==512 and model.cfg['test_ray_num']==1024
                and model.cfg['reg_mat'] and model.cfg['reg_diffuse_light'] and model.cfg['reg_diffuse_light_lambda']==.1
                and model.cfg['rgb_loss']=='charbonier'
                and net.cfg['reg_change'] and net.cfg['reg_min_max'] and net.cfg['geometry_type']=='schlick'
                and (net.cfg['change_type'],net.cfg['change_eps'],net.cfg['reg_lambda1'])==('gaussian',.05,.005)
                and net.cfg['diffuse_sample_num']==512 and net.cfg['specular_sample_num']==256
                and net.cfg['outer_light_version']=='direction' and net.cfg['random_azimuth']
                and not net.cfg['human_lights'] and not net.cfg['is_real']
                and net.cfg['light_exp_max']==net.cfg['inner_light_exp_max']==5.0,'Native official Stage II recipe differs')
        lr=t.lr_manager
        require(type(t.optimizer) is torch.optim.Adam and not t.optimizer.state
                and t.optimizer.defaults==dict(lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0,amsgrad=False)
                and (lr.warm_up_end,lr.end_iter,lr.learning_rate,lr.learning_rate_alpha)==(1000,100000,5e-4,.05),
                'Official Stage II optimizer/cosine differs')
        r['initial_network_sha256']=state_sha(model.state_dict())
        r['trainable_parameters']=sum(p.numel() for p in model.parameters() if p.requires_grad)
        r['effective_shader']=net.cfg
        validate=t.val_evaluator

        def validation(*a,**kw):
            nonlocal role
            step=a[3]+1
            require(step==r['updates']==5000*(len(r['validation'])+1),'Stage II validation cadence differs')
            charge('validation_calls',1)
            role='validation'
            try:
                data,psnr=validate(*a,**kw)
            finally:
                role='train'
            require(math.isfinite(float(psnr)) and all(np.isfinite(v).all() for v in data.values()),'Invalid native validation score')
            r['validation'].append(dict(step=step,PSNR=float(psnr)))
            return data,psnr
        t.val_evaluator=validation
        persist()

    t=Trainer(cfg)
    first,sites=boundaries(g.parent.CODE_MOUNT/'train/trainer.py')
    native_code=t.run.__func__.__code__
    require(Path(native_code.co_filename)==g.parent.CODE_MOUNT/'train/trainer.py' and
            native_code.co_firstlineno==first and sys.gettrace() is None,'Foreign Stage II optimizer loop')
    boundaries_by_line={line:name for name,line in sites.items()}
    acquisition=RGBOnly(root,cameras,f['splits'])
    owned={}
    gradients={}
    before=None
    probes={1,2,1000,2000,5000,10000,50000,100000}

    def observe(frame,event,arg):
        nonlocal before,gradients
        if frame.f_code is not native_code:
            return None
        if event!='line':
            return observe
        loc=frame.f_locals
        for key in ('train_iter','pbar'):
            if key in loc:
                owned[key]=loc[key]
        point=boundaries_by_line.get(frame.f_lineno)
        if point=='initialized':
            initialize()
        elif point=='before_forward':
            require(loc['train_data']=={'step':r['updates']} and loc['start_step']==0,'Unexpected native fit payload')
            if r['updates']==1000:
                require(r['lifecycle_1000']['optimizer_and_weights_replayed'],'Incomplete natural 1k gate')
        elif point=='before_backward':
            require(bool(torch.isfinite(loc['loss']).item()),'Nonfinite Stage II objective')
            if loc['step']<2:
                outputs=loc['outputs']
                require(set(loc['log_info'])=={'loss_rgb','loss_mat_reg','loss_diffuse_light'}
                        and all(outputs[k].shape==(512,n) and torch.isfinite(outputs[k]).all().item()
                                for k,n in (('rgb_pr',3),('albedo',3),('metallic',1),('roughness',1))),
                        'Native Stage II initial forward or objective inventory differs')
        elif point=='before_optimizer' and loc['step']+1 in probes:
            gradients={}
            for name,param in t.network.named_parameters():
                if param.grad is not None:
                    value=float(param.grad.detach().norm())
                    require(math.isfinite(value),'Nonfinite Stage II gradient '+name)
                    group=name.split('.')[1]
                    gradients[group]=gradients.get(group,0.)+value**2
            require(gradients and any(gradients.values()),'No finite Stage II gradient activity')
            if loc['step']<2:
                before=state_sha(t.network.state_dict())
        elif point=='after_optimizer':
            charge('optimizer_updates',1)
            r['updates']+=1
            step=r['updates']
            if step in probes:
                loss={k:float(v.detach().mean()) for k,v in loc['log_info'].items() if k.startswith('loss')}
                row=dict(step=step,loss=loss,lr=float(loc['lr']),gradient_l2_squared=gradients)
                if step<=2:
                    changed=state_sha(t.network.state_dict())!=before
                    row['parameters_changed']=changed
                    require(changed==(step==2) and gradients.get('outer_light',0)>0 and gradients.get('inner_light',0)>0,
                            'Native warmup or learned-light gradient check failed')
                r['probes'].append(row)
                persist()
        return observe

    def timeout(signum,frame):
        raise TimeoutError('Natural Stage II 1k lifecycle timeout')

    with ExitStack() as stack:
        stream=stack.enter_context((out/'fit-indices.bin').open('xb'))
        require(bool(os.statvfs(root).f_flag&os.ST_RDONLY),'Fitting data must be read-only')
        for mod in (renderer,train_dataset):
            for key in ('parse_database_name','get_database_split'):
                stack.enter_context(patch.object(mod,key,getattr(mod,key)))
        stack.enter_context(patch.object(renderer,'build_imgs_info',renderer.build_imgs_info))
        acquisition.bind(database,renderer,train_dataset)
        for name,fn in (('trace',traced),('trace_in_batch',tracing_batch),('shade',shaded),
                        ('_construct_ray_batch',construct_indexed),('train_step',ledger)):
            stack.enter_context(patch.object(cls,name,fn))
        stack.enter_context(patch.object(workers,'validate_worker',validate_worker))
        stack.enter_context(workers.spawned_loaders(official,r))
        alarm=signal.signal(signal.SIGALRM,timeout)
        try:
            delay=f['resources']['first_checkpoint_seconds']-elapsed()
            require(delay>0,'Stage II 1k deadline before Trainer.run')
            signal.setitimer(signal.ITIMER_REAL,delay)
            sys.settrace(observe)
            t.run()
        finally:
            sys.settrace(None)
            signal.setitimer(signal.ITIMER_REAL,0)
            signal.signal(signal.SIGALRM,alarm)
            for obj,method in ((owned.get('train_iter'),'_shutdown_workers'),(owned.get('pbar'),'close'),
                               (getattr(getattr(t,'logger',None),'writer',None),'close')):
                close=getattr(obj,method,None)
                if callable(close):
                    close()
            torch.set_default_tensor_type('torch.FloatTensor')
            r['data_access']=acquisition.data_reads
            persist()
    require(not multiprocessing.active_children() and r['updates']==g.STEPS and len(r['validation'])==20
            and r['checkpoint_loads']==1 and r['periodic_saves']==200 and
            set(r['checkpoints'])=={'1000','10000','100000'},'Stage II lifecycle incomplete')
    r['validation_workers']=loader_count(out,'validation')
    r['ledger_bytes']=(out/'fit-indices.bin').stat().st_size
