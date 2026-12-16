"""Bounded latent tensor and photometric exports from already loaded owned endpoints."""
from pathlib import Path

import numpy as np

from infrastructure.signatures import require


def principal(q,frame,gap_floor):
    """Return squared-width eigenvalues and sign-ambiguous world principal axes."""
    value,vectors=np.linalg.eigh(q.astype(np.float64))
    require(np.isfinite(value).all() and (value>0).all(),'Invalid latent SPD')
    ratio=np.sqrt(value[:,1]/value[:,0])
    orientation=(frame@vectors[:,:,1:2]).squeeze(-1)
    valid=(value[:,1]-value[:,0])/value[:,1]>=gap_floor
    return value,ratio,orientation,valid


def export(model,folder,f,args,torch,row):
    from dataset import database,train_dataset
    from network import renderer
    from benchmarks.bell_geometry_e11 import mesh_arrays
    from experiments import sphere_nero
    from scientific_variants import sphere_native_learned_v2 as shader

    cfg=f['tensor']
    fields=[]
    if not row.get('no_supported_surface'):
        vertices,_=mesh_arrays(folder/'candidate.ply')
        require(len(vertices)<=cfg['mesh_vertices_cap'],'Tensor export vertex limit')
        for ii in range(0,len(vertices),cfg['batch']):
            xyz=torch.from_numpy(vertices[ii:ii+cfg['batch']].astype('f4')).cuda()
            grad=model.sdf_network.gradient(xyz).detach()
            normal=torch.nn.functional.normalize(grad,dim=-1)
            frame=shader.anchored.base.spd.frame(normal)
            feature=model.sdf_network(xyz)[:,1:]
            head=model.color_network
            logits=torch.nn.functional.linear(feature,head.tensor,head.tensor_bias)
            q=shader.bandwidth(logits,frame,f['arms'][args.arm]['eta'])
            fields.append((q.cpu().numpy(),frame.cpu().numpy(),normal.cpu().numpy(),
                           (torch.linalg.norm(grad,dim=1)>1e-8).cpu().numpy()))
        q,frame,normal,qualified=(np.concatenate(parts) for parts in zip(*fields))
        eigen,ratio,axis,eligible=principal(q,frame,cfg['orientation_gap'])
        np.savez_compressed(folder/'tensor.npz',vertices=vertices,normal=normal,eigenvalues=eigen,ratio=ratio,
                            principal_axis=axis,orientation_eligible=eligible&qualified,normal_qualified=qualified)
        row['tensor_vertices']=len(vertices)
    else:
        row['tensor_vertices']=0

    # Use the original camera-5 validation photometric dispatch. This is an
    # evaluation-only mount, distinct from the parent checkpoint mount.
    source=Path('/inputs/training')
    arm=f['arms'][args.arm]
    cameras=sphere_nero.validate(source,arm['files'],f['splits'],arm['files']['cameras.json']['sha256'])
    with sphere_nero.bind(database,renderer,train_dataset,source,cameras,f['splits'],f['seed']):
        model.test_ids=f['splits']['validation']
        require(model.test_ids==[cfg['view']],'Diagnostic camera differs')
        db=renderer.parse_database_name('syn/sphere',str(source))
        model.database=db
        model.test_imgs_info=renderer.imgs_info_to_torch(
            renderer.build_imgs_info(db,model.test_ids,model.is_nerf),'cpu')
        observed={'rays':0,'final_slots':0}
        core=model.render_core
        def count(rays_o,rays_d,z_vals,*a,**kw):
            observed['rays']+=len(rays_o)
            observed['final_slots']+=z_vals.numel()
            require(observed['rays']<=cfg['validation_rays'] and
                    observed['final_slots']<=cfg['validation_sample_slots'],'Diagnostic render budget')
            return core(rays_o,rays_d,z_vals,*a,**kw)
        model.render_core=count
        try:
            answer=model(dict(eval=True,index=0,step=row['step']-1))
        finally:
            model.render_core=core
            torch.set_default_tensor_type('torch.FloatTensor')
        require(observed==dict(rays=cfg['validation_rays'],final_slots=cfg['validation_sample_slots']),
                'Diagnostic photo inventory differs')
        prediction,target=(answer[k].detach().cpu().numpy() for k in ('ray_rgb','gt_rgb'))
        require(prediction.shape==target.shape==(270,270,3) and
                np.isfinite(prediction).all() and np.isfinite(target).all(),'Invalid camera RGB diagnostic')
        pose,K=cameras[cfg['view']]
        np.savez_compressed(folder/'camera5-rgb.npz',prediction=prediction,target=target,pose=pose,
                            K=(np.diag([.25,.25,1.])@K).astype('f4'))
        row['tensor_diagnostic_photo']=observed


def analyze(f,root,out):
    """Camera-5 common-support spatial associations, without new neural queries."""
    import open3d as o3d
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr
    from benchmarks.bell_geometry_e11 import mesh_arrays
    from benchmarks.sphere_native_continuation import g,ARMS,STEPS
    from experiments.score_sphere_nero import scene,stats

    threads=f['scoring']['cpu_threads']
    reference=f['reference']
    with np.load(g.check(Path(reference['path']),reference['identity']),allow_pickle=False) as z:
        ref,_=scene(o3d,z['vertices'],z['faces'],threads)
    rows={}
    def rays(pose,K):
        y,x=np.indices((270,270)).reshape(2,-1)
        d=np.column_stack(((x+.5-K[0,2])/K[0,0],(y+.5-K[1,2])/K[1,1],np.ones(len(x))))@pose[:,:3]
        d/=np.linalg.norm(d,axis=1,keepdims=True)
        o=-pose[:,:3].T@pose[:,3]
        return np.column_stack((np.broadcast_to(o,d.shape),d)).astype('f4')
    def hit(db,batch):
        return {k:v.numpy() for k,v in db.cast_rays(o3d.core.Tensor(batch),nthreads=threads).items()}

    lines=0
    target_rays,target=None,None
    for step in STEPS:
        paired={}
        for arm in ARMS:
            folder=root/arm/'evaluate'/str(step)
            with np.load(folder/'camera5-rgb.npz',allow_pickle=False) as z:
                photo=np.linalg.norm(z['prediction']-z['target'],axis=2).ravel()
                ray=rays(z['pose'],z['K'])
                axial=ray[:,3:]@z['pose'][2,:3]
            if target is None:
                target_rays=ray
                target=hit(ref,ray)
                lines+=len(ray)
            require(np.array_equal(ray,target_rays),'Diagnostic camera rays differ')
            if not (folder/'tensor.npz').exists():
                rows[f'{arm}-{step}']=dict(status='empty')
                continue
            v,t=mesh_arrays(folder/'candidate.ply')
            candidate,nonzero=scene(o3d,v,t,threads)
            require(candidate is not None,'Tensor mesh unexpectedly empty')
            pred=hit(candidate,ray)
            lines+=len(ray)
            keep=np.isfinite(pred['t_hit'])&np.isfinite(target['t_hit'])
            prim=pred['primitive_ids'][keep]
            uv=pred['primitive_uvs'][keep]
            tri=t[nonzero][prim]
            weight=np.column_stack((1-uv.sum(1),uv))
            with np.load(folder/'tensor.npz',allow_pickle=False) as z:
                require(np.array_equal(z['vertices'],v),'Detached tensor vertex order')
                ratio=z['ratio']
                eligible=z['orientation_eligible']
                mapped=(ratio[tri]*weight).sum(1)
                surface_ratio=stats(ratio)
                eigenvalues=[stats(vec) for vec in z['eigenvalues'].T]
                orientation=int(eligible.sum())
            depth=abs((pred['t_hit'][keep]-target['t_hit'][keep])*axial[keep])
            paired[arm]=dict(keep=keep,fields=(mapped,photo[keep],depth))
            rows[f'{arm}-{step}']=dict(surface_ratio=surface_ratio,eigenvalues=eigenvalues,
                                      orientation_eligible=orientation,mesh_vertices=len(v),
                                      camera5_reference_hits=int(np.isfinite(target['t_hit']).sum()))
        if set(paired)!=set(ARMS):
            continue
        common=paired['I-A']['keep']&paired['T-A']['keep']
        fig,axes=plt.subplots(2,3,figsize=(9,6),layout='constrained')
        for j,arm in enumerate(ARMS):
            item=paired[arm]
            values=[x[common[item['keep']]] for x in item['fields']]
            def relation(a,b):
                if len(a)<=2 or np.ptp(a)<=1e-8 or np.ptp(b)<=1e-8:
                    return None
                return float(spearmanr(a,b).statistic)
            rows[f'{arm}-{step}'].update(common_pixels=int(common.sum()),
                latent_ratio_rgb_spearman=relation(values[0],values[1]),
                latent_ratio_depth_spearman=relation(values[0],values[2]),
                rgb_depth_spearman=relation(values[1],values[2]),
                matched_ratio=stats(values[0]),matched_display_rgb_norm=stats(values[1]),matched_axial_error=stats(values[2]))
            maps=[]
            for axis,vec,name,bounds in zip(axes[j],values,('Latent width ratio','Display RGB residual norm','Axial depth error'),
                                           ((1,4),(0,.2),(0,.03))):
                full=np.full(len(common),np.nan,np.float32)
                full[common]=vec
                maps.append(full.reshape(270,270))
                im=axis.imshow(maps[-1],vmin=bounds[0],vmax=bounds[1],cmap='magma')
                axis.set_title(f'{arm} · {name}')
                axis.set_axis_off()
                fig.colorbar(im,ax=axis,shrink=.65)
            np.savez_compressed(out/f'camera5-{arm}-{step}-spatial.npz',ratio=maps[0],rgb=maps[1],depth=maps[2])
        fig.savefig(out/f'camera5-{step}-latent-spatial-comparison.png',dpi=210)
        plt.close(fig)
    require(lines<=f['scoring']['tensor_primary_ray_slots'],'Diagnostic CPU ray cap')
    return dict(primary_rays=lines,view='5 at original validation resolution',
                interpretation='Stage-I latent parameters; descriptive association on matched pixel support',
                observations=rows)
