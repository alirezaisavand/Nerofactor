"""Full-raster native and independent direct-only NeRO Stage II scoring."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks import bell_nero_gate30 as g
from infrastructure.signatures import require

COMPONENTS=('diffuse','specular','RGB')
NPIX=128**2
TRAIN=Path('/inputs/training-result')


def input_path(f,group,name,native=False):
    row=f['evaluation_inputs'][group]
    root=Path('/inputs')/group if native else Path(row['root'])
    return g.check(root/name,row['files'][name])


def numbers(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def capture(path,**arrays):
    with path.open('xb') as stream:
        np.savez_compressed(stream,**arrays)


def ggx_cosine(torch,wi,wo,n,alpha,albedo,metal):
    """Independent cosine-weighted native BRDF with native D and G stabilizers."""
    clamp=lambda a:torch.clamp(a,0.,1.)
    nv=clamp((wo*n).sum(-1,keepdim=True))
    nl=clamp((wi*n[:,None]).sum(-1))
    h=torch.nn.functional.normalize(wo[:,None]+wi,dim=-1)
    nh=clamp((n[:,None]*h).sum(-1))
    hv=clamp((h*wo[:,None]).sum(-1))
    a2=alpha.square()
    D=a2/(np.pi*(nh.square()*(a2-1)+1).square()+1e-4)
    k=alpha/2
    gl=nl/(nl*(1-k)+k+1e-5)
    f0=.04*(1-metal)+metal*albedo
    F=f0[:,None]+(1-f0[:,None])*(1-hv[...,None])**5
    # Cancelling NoV against native Gv leaves no dividing cosine at grazing.
    light_factor=D*gl/(4*(nv*(1-k)+k+1e-5))
    fs=F*torch.where(nv>0,light_factor,torch.zeros_like(light_factor))[...,None]
    fd=albedo[:,None]*(1-metal[:,None])*nl[...,None]/np.pi
    return fd,fs


def integrate(f,view,rows,grid,tracer,learned,torch,charge):
    from benchmarks.bell_reference_e11 import basis,environment
    from experiments.bell_quadrature_e11e import midpoint_grid,query_visibility
    local,domega=midpoint_grid(grid)
    values=np.zeros((len(rows),len(g.ROLES),3,3),np.float64)
    visibility=np.zeros(len(rows),np.int64)
    tns=lambda a:torch.from_numpy(np.ascontiguousarray(a,dtype=np.float64)).cuda()
    for start in range(0,len(rows),4):
        sl=slice(start,min(start+4,len(rows)))
        selected=rows[sl]
        p,n,wo,a,kd,m=(tns(view[k][selected]) for k in ('position','normal','outgoing','alpha','albedo','metallic'))
        t,b=basis(n)
        accum=torch.zeros((len(selected),len(g.ROLES),2,3),device='cuda',dtype=torch.float64)
        for j in range(0,len(local),16384):
            x=tns(local[j:j+16384])
            wi=x[None,:,0,None]*t[:,None]+x[None,:,1,None]*b[:,None]+x[None,:,2,None]*n[:,None]
            cost=len(selected)*len(x)
            charge('independent_shadow_slots',cost)
            visible,_=query_visibility(torch,tracer,p,wi)
            per_point=visible.sum(1).cpu().numpy()
            visibility[sl]+=per_point
            charge('independent_BRDF_directions',cost)
            diffuse,specular=ggx_cosine(torch,wi,wo,n,a,kd,m)
            estimated=torch.zeros_like(wi)
            charge('learned_environment_directions',int(per_point.sum()))
            if per_point.any():
                estimated[visible]=learned(wi[visible].float()).to(torch.float64)
            charge('analytic_environment_directions',2*cost)
            light=[estimated,*(environment(wi,f['lights'][name]) for name in ('L1','third'))]
            charge('independent_component_directions',3*cost)
            for i,L in enumerate(light):
                L=L*visible[...,None]*domega
                accum[:,i,0]+=(diffuse*L).sum(1)
                accum[:,i,1]+=(specular*L).sum(1)
        values[sl,:,:2]=accum.cpu().numpy()
    values[:,:,2]=values[:,:,0]+values[:,:,1]
    return dict(pixels=view['pixels'][rows],grid=np.array(grid),components=values,visibility=visibility)


def valid_training(f,args,root):
    train=g.read(root/'receipt.json')
    known=dict(g.context(f,args),phase='train')
    require(all(train.get(k)==v for k,v in known.items()) and train['status']=='complete' and train['cleanup_verified']
            and train['updates']==100000 and train['checkpoint_loads']==1 and train['validation'][-1]['step']==100000
            and train['lifecycle_1000']['optimizer_and_weights_replayed'] and len(train['lifecycle_1000']['workers'])==8
            and len(train['validation_workers'])==8 and len(train['validation'])==20
            and train['periodic_saves']==200 and 1<=train['best_saves']<=20
            and sum(x['slots'] for x in train['first_native_incident'])==2*512*768 and train['native_camera_witness']['cameras']==122
            and train['ledger_bytes']==51200000*4 and len(train['initial_network_sha256'])==64
            and all(train['counters'][k]==v for k,v in (
                ('optimizer_updates',100000),('train_shaded_points',51200000),('train_shader_calls',100000),
                ('train_primary_rays',1998848),('validation_primary_rays',327680),('train_shadow_slots',39321600000))),
            'Incomplete or foreign official material training')
    for name in ('fit-pixels.npy','fit-indices.bin',*(f'model-step{s}.pth' for s in (1000,*g.ENDPOINTS))):
        g.check(root/name,train['artifacts'][name])
    return train


def run(f,args,out,r,torch,charge,persist,elapsed):
    import yaml
    import nvdiffrast.torch.ops as ops
    from skimage.io import imread
    from utils.base_utils import color_map_forward
    from network import renderer,field
    from experiments.bell_nero_gate29_train import own_checkpoint,state_sha
    from experiments.bell_nero_gate30_train import load_mesh,MESH
    from experiments.cat_confirmation_render_gate18 import solve as paired
    from experiments.bell_quadrature_e11e import controls
    from infrastructure.g_checkpoint import strict_network_load
    from infrastructure.material_recovery_e13_evaluation import native_tensor_default
    from benchmarks.donut_nero_gate7_v1 import observe_linear,linear_components

    g.check(Path(ops._get_plugin().__file__),f['jit_cache']['nvdiffrast_plugin/nvdiffrast_plugin.so'])
    trained=valid_training(f,args,TRAIN)
    r['training_receipt']=g.item(TRAIN/'receipt.json')
    step=int(args.phase.split('-')[-1])
    cfg=yaml.safe_load(g.check(g.parent.CODE_MOUNT/g.CONFIG,f['mounted_official'][g.CONFIG]).read_text())
    cfg['mesh']=str(g.check(MESH,f['mesh']['selected']))
    cls=renderer.NeROMaterialRenderer
    # Evaluation supplies numeric held rasters directly. No DB constructor or
    # camera-split code executes on these data.
    with patch.object(cls,'_init_dataset',lambda self,is_train: require(not is_train,'Evaluation attempted training')):
        model=cls(cfg,is_train=False)
    load_mesh(model,f)
    path=TRAIN/f'model-step{step}.pth'
    expected=trained['checkpoints'][str(step)]
    r['checkpoint_window']=str(path)
    try:
        identity,cp=own_checkpoint(path,step,model,torch,expected=expected['identity'])
    finally:
        del r['checkpoint_window']
    strict_network_load(model,cp['network_state_dict'],torch)
    del cp
    state=state_sha(model.state_dict())
    require(state==expected['network_sha256'],'Endpoint model state differs')
    model.cuda().eval()
    r.update(step=step,checkpoint=identity,cameras={},quadrature=controls())
    cal=numbers(input_path(f,'oracle','calibrations-safe.npz',True))
    directions=numbers(input_path(f,'gate23','Final-Ambient-Joint/step-10000/illumination.npz',True))['directions']
    require(directions.shape==(128,256,3) and directions.dtype==np.float64,'Gate 23 light grid differs')
    shader=model.shader_network
    base_get_lights=shader.get_lights
    hashes=[]

    def observe_lights(points,dirs,human):
        charge('native_shadow_slots',dirs.shape[0]*dirs.shape[1])
        hashes.append(sha256(dirs.detach().cpu().numpy().tobytes()).hexdigest())
        return base_get_lights(points,dirs,human)

    def native_components(batch,mask):
        values=np.zeros((NPIX,3,3),np.float32)
        srgb=np.zeros((NPIX,3),np.float32)
        materials={k:np.zeros((NPIX,d),np.float32) for k,d in (('albedo',3),('roughness',1),('metallic',1))}
        for start in range(0,NPIX,1024):
            sl=slice(start,start+1024)
            take=mask[sl]
            count=int(take.sum())
            if not count:
                continue
            charge('native_shader_calls',1)
            charge('native_shaded_points',count)
            resolved=[batch[k][sl][take] for k in ('inters','rays_d','normals','human_poses')]
            events=[]
            with observe_linear(field,events):
                result=model.shade(resolved[0],-resolved[1],resolved[2],resolved[3],False)
            d,s,total=linear_components(events)
            require(torch.equal(total,d+s) and torch.equal(result['rgb_pr'],field.linear_to_srgb(total)),
                    'Native linear reconstruction/component identity differs')
            srgb[sl][take]=result['rgb_pr'].cpu().numpy()
            values[sl][take]=torch.stack([d,s,total],dim=1).cpu().numpy()
            for name in materials:
                materials[name][sl][take]=result[name].cpu().numpy()
        require(np.isfinite(values).all() and (values>=0).all() and
                all(np.isfinite(a).all() and (a>=0).all() and (a<=1).all() for a in materials.values()),
                'Nonfinite or unsupported native material')
        return values,srgb,materials

    refined_total=0
    with torch.no_grad(),patch.object(shader,'get_lights',observe_lights):
        def learned(x):
            return shader.predict_outer_lights(None,x)
        charge('environment_map_directions',128*256)
        light=learned(torch.from_numpy(directions.reshape(-1,3)).cuda().float()).cpu().numpy().reshape(directions.shape)
        capture(out/'illumination.npz',directions=directions,linear_RGB=light)
        for c in f['splits']['held_view_nvs']:
            i=int(c)
            im=color_map_forward(imread(input_path(f,'acquisition',f'images/{c}.png',True))[None,...,:3]).astype(np.float32)
            info=dict(imgs=torch.from_numpy(im).permute(0,3,1,2),poses=torch.from_numpy(cal['pose'][i:i+1]),
                      Ks=torch.from_numpy(cal['K'][i:i+1]))
            require(info['imgs'].shape==(1,3,128,128),'Held raster differs')
            charge('primary_rays',NPIX)
            with native_tensor_default(torch):
                batch=model._construct_ray_batch(info,'cuda',False)
                hits=batch['hit_mask'].flatten().cpu().numpy()
                require(hits.dtype==bool and hits.shape==(NPIX,),'Native held mask differs')
                require(torch.isfinite(batch['depth']).all().item(),'Nonfinite Stage II visibility depth')
                hashes.clear()
                full,srgb,materials=native_components(batch,hits)
                full_hash=list(hashes)
                hashes.clear()
                with patch.object(shader,'get_inner_lights',lambda p,d,n:torch.zeros_like(p)):
                    native_direct,_,same=native_components(batch,hits)
                require(hashes==full_hash and all(np.array_equal(v,same[k]) for k,v in materials.items()),
                        'Native inner-light attribution changed proposals or the material')
            pixels=np.flatnonzero(hits)
            require(len(pixels)>0,'No NeRO Stage II held hits')
            native=dict(pixels=pixels,position=batch['inters'][hits].cpu().numpy(),normal=batch['normals'][hits].cpu().numpy(),
                        outgoing=-batch['rays_d'][hits].cpu().numpy(),depth=batch['depth'][hits].flatten().cpu().numpy(),
                        alpha=materials['roughness'][hits],albedo=materials['albedo'][hits],metallic=materials['metallic'][hits])
            require(np.isfinite(native['position']).all() and np.max(np.abs(np.linalg.norm(native['normal'],axis=1)-1))<=2e-6
                    and (native['alpha']>=.04**2-1e-7).all(),'Invalid endpoint material or normals')
            capture(out/f'native-{c}.npz',**native,full=full,direct=native_direct,inner=full-native_direct,
                    srgb=srgb,rgb_target=im.reshape(NPIX,3))
            capture_dir=out/f'quadrature-{c}'
            capture_dir.mkdir()
            def fetch(ids,grid,kind):
                z=integrate(f,native,ids['rows'],grid,model.ray_tracer,learned,torch,charge)
                capture(capture_dir/f'{kind}-{grid}.npz',**z)
                return z
            state_q,refined,gates=paired(pixels,fetch,g.ROLES,refined_total,128)
            refined_total+=len(refined)
            capture(out/f'camera-{c}.npz',**state_q)
            r['cameras'][c]=dict(hits=len(pixels),nonpositive=int(
                ((native['normal']*native['outgoing']).sum(1)<=0).sum()),refined=refined,convergence=gates,
                 paired_native_direction_digests=full_hash)
            persist()
    require(state_sha(model.state_dict())==state,'Endpoint evaluation modified NeRO weights')
    require(r['counters']['primary_rays']==5*NPIX and r['counters']['environment_map_directions']==128*256,
            'Incomplete independent held evaluation')


def truth_fields(f,c):
    from experiments.render_bell_practical_joint_gate23 import merge
    clean=lambda group,name:numbers(input_path(f,group,name))
    ref=clean('oracle',f'rays/{c}.npz')
    labels=clean('oracle',f'labels/{c}.npz')
    target=clean('l1',f'camera-{c}.npz')
    patch=clean('acquisition',f'patches/{c}.npz')
    ids=np.flatnonzero(ref['hit'])
    l1=merge(target,patch,ids)
    third=clean('gate23',f'reference/third-camera-{c}.npz')
    require(np.array_equal(l1['pixels'],third['pixels']) and np.array_equal(ids,labels['pixel_indices']),
            'Archived oracle held support differs')
    return ref,labels,{'L1':l1,'third':third}


def raster(values,ids):
    output=np.zeros((NPIX,*values.shape[1:]),dtype=values.dtype)
    output[ids]=values
    return output


def scalar_errors(albedo,metal,ids,labels):
    rows=np.searchsorted(labels['pixel_indices'],ids)
    require(np.array_equal(labels['pixel_indices'][rows],ids),'Physical mask contains pixels without labels')
    a=albedo[ids]-labels['color'][rows]
    m=metal[ids].reshape(-1)-labels['metallic'][rows].reshape(-1)
    return dict(points=len(ids),base_color_MAE=float(np.mean(abs(a))) if len(ids) else None,
                base_color_bias=a.mean(0).tolist() if len(ids) else None,
                metallic_MAE=float(np.mean(abs(m))) if len(ids) else None,
                metallic_bias=float(m.mean()) if len(ids) else None)


def compare(f,output,endpoint):
    from benchmarks.bell_geometry_gate10_v1 import paired_surface
    from experiments.analyze_bell_practical_joint_gate23 import residual_sums,pool_scores,interaction_sums,pool_interactions
    from experiments.analyze_bell_joint_gate20 import light_metrics
    from experiments.bell_tensor_gate16_v2 import reference_map

    pooled=defaultdict(list)
    interactions=defaultdict(list)
    geometry_interactions=defaultdict(list)
    plot_rows=[]
    cameras={}
    endpoint_name=endpoint.name
    for c in f['splits']['held_view_nvs']:
        ref,label,target=truth_fields(f,c)
        native=numbers(endpoint/f'native-{c}.npz')
        ip= native['pixels']
        z=numbers(endpoint/f'camera-{c}.npz')
        require(np.array_equal(ip,z['pixels']),'Native and independent endpoints changed held eligibility')
        project=numbers(input_path(f,'gate23',f'held/camera-{c}.npz'))
        project_support=numbers(input_path(f,'gate23',f'held/camera-{c}-support.npz'))
        project_render=numbers(input_path(f,'gate23',f'Final-Ambient-Joint/step-10000/camera-{c}/materials.npz'))
        audit=numbers(input_path(f,'gate22_audit',f'rasters/{c}.npz'))
        jp=project['pixels']
        require(np.array_equal(project_support['pixels'],jp),'Archived Gate 23 rendering support changed')
        hit=raster(np.ones(len(ip),bool),ip)
        true=ref['hit']
        other_hit=audit['reconstructed_hit']
        geometry,eligible=paired_surface(dict(hit=true,position=ref['positions'],normal=ref['normals'],depth=ref['depth']),
            dict(hit=hit,position=raster(native['position'],ip),normal=raster(native['normal'],ip),
                 depth=raster(native['depth'],ip)),ref['directions'])
        common=eligible['valid']&raster(project_support['true_defined'],jp)
        ndefined=np.ones(NPIX,bool)
        pdefined=~other_hit|raster(np.ones(len(jp),bool),jp)
        both_defined=ndefined&pdefined
        scopes=dict(common_valid=common,full_joint_defined=both_defined,oracle_foreground=both_defined&true,
                    foreground_union=both_defined&(true|hit|other_hit),shared_background=~(true|hit|other_hit),
                    NeRO_excess=both_defined&hit&~true,NeRO_missing=both_defined&true&~hit,
                    NeRO_invalid_common=both_defined&hit&true&~eligible['valid'],
                    Gate23_excess=both_defined&other_hit&~true,Gate23_missing=both_defined&true&~other_hit,
                    Gate23_invalid_common=both_defined&other_hit&true&~raster(project_support['true_defined'],jp))
        method_scores={}
        sRGB_scores={}
        target_l1=raster(target['L1']['components'][1,:,0],target['L1']['pixels'])
        compensation={}
        for method in ('NeRO','Gate23'):
            roles={role:raster((z if method=='NeRO' else project)['components'][1,:,i],ip if method=='NeRO' else jp)
                   for i,role in enumerate(g.ROLES)}
            roles['native_full']=native['full'] if method=='NeRO' else np.stack([
                project_render[k].reshape(NPIX,3) for k in ('linear_diffuse','linear_specular','linear_rgb')],axis=1)
            if method=='NeRO':
                roles['native_matched_outer_only']=native['direct']
            else:
                for i,role in enumerate(('L1_true_receiving','third_true_receiving'),3):
                    roles[role]=raster(project['components'][1,:,i],jp)
            defined=ndefined if method=='NeRO' else pdefined
            own_hit=hit if method=='NeRO' else other_hit
            local=dict(scopes,full_own_defined=defined,own_hits_defined=defined&own_hit)
            method_scores[method]={}
            sRGB_prediction=native['srgb'] if method=='NeRO' else project_render['rgb_pr'].reshape(NPIX,3)
            sRGB_scores[method]={}
            for scope,use in local.items():
                sums=residual_sums(sRGB_prediction[use],native['rgb_target'][use])
                pooled[method,'native_sRGB',scope,'RGB'].append(sums)
                sRGB_scores[method][scope]=pool_scores([sums])
            for role,value in roles.items():
                truth=target['third' if role.startswith('third') else 'L1']
                want=raster(truth['components'][1,:,0],truth['pixels'])
                method_scores[method][role]={}
                for scope,use in local.items():
                    method_scores[method][role][scope]={}
                    for i,component in enumerate(COMPONENTS):
                        valid=use&scopes['common_valid'] if role.endswith('true_receiving') else use
                        row=residual_sums(value[valid,i],want[valid,i])
                        pooled[method,role,scope,component].append(row)
                        method_scores[method][role][scope][component]=pool_scores([row])
            fixed=roles['L1'][common]-target_l1[common]
            shift=roles['learned_direct'][common]-roles['L1'][common]
            if method=='Gate23':
                fixed_geometry=roles['L1_true_receiving'][common]-target_l1[common]
                material_change=roles['L1'][common]-roles['L1_true_receiving'][common]
                for i,name in enumerate(COMPONENTS):
                    geometry_interactions[name].append(interaction_sums(fixed_geometry[:,i],material_change[:,i],shift[:,i]))
            compensation[method]={}
            for i,name in enumerate(COMPONENTS):
                cross=dict(
                    points=int(common.sum()),fixed_light_squared=float(np.square(fixed[:,i]).sum()),
                    learned_light_shift_squared=float(np.square(shift[:,i]).sum()),
                    interaction_twice_dot=float(2*(fixed[:,i]*shift[:,i]).sum()))
                interactions[method,name].append(cross)
                compensation[method][name]=cross
        select=np.flatnonzero(common)
        record=dict(geometry=geometry,scopes={k:int(v.sum()) for k,v in scopes.items()},
                    supported_undefined={'NeRO':int((hit&~ndefined).sum()),'Gate23':int((other_hit&~pdefined).sum())},
                    NeRO=scalar_errors(raster(native['albedo'],ip),raster(native['metallic'],ip),select,label),
                    Gate23=scalar_errors(project_render['kd'].reshape(NPIX,3),project_render['metallic'].reshape(NPIX,1),select,label),
                    signed_bias_definition='prediction minus same calibrated oracle label on shared valid support',
                    scores=method_scores,native_sRGB=sRGB_scores,compensation=compensation)
        if len(select):
            masks={'NeRO':np.searchsorted(ip,select),'Gate23':np.searchsorted(jp,select)}
            record['incident_visible_fraction_own_hemisphere_p05_median_p95']={
                name:np.quantile((v['visibility'][1]/np.square(v['grids'][1]))[masks[name]],(.05,.5,.95)).tolist()
                for name,v in (('NeRO',z),('Gate23',project))}
        record['NeRO_native_GGX_alpha']=np.quantile(native['alpha'].ravel(),[.05,.5,.95]).tolist()
        record['NeRO_independent_minus_native_direct']={
            name:pool_scores([residual_sums(z['components'][1,:,0,j],native['direct'][ip,j])])
            for j,name in enumerate(COMPONENTS)}
        record['NeRO_native_GGX_perceptual_roughness']=np.quantile(np.sqrt(native['alpha'].ravel()),[.05,.5,.95]).tolist()
        record['NeRO_native_inner_components']={name:dict(own_hit_mean_rgb=native['inner'][hit,j].mean(0).tolist(),
            shared_valid_mean_rgb=native['inner'][common,j].mean(0).tolist() if common.any() else None)
            for j,name in enumerate(COMPONENTS)}
        cameras[c]=record
        truth=raster(target['third']['components'][1,:,0,2],target['third']['pixels'])
        nero=raster(z['components'][1,:,2,2],ip)
        ambient=raster(project['components'][1,:,2,2],jp)
        plot_rows.append((c,truth,nero,ambient,common,pdefined))

    illumination={}
    for name,z in (
        ('NeRO',numbers(endpoint/'illumination.npz')),
        ('Gate23',numbers(input_path(f,'gate23','Final-Ambient-Joint/step-10000/illumination.npz')))):
        illumination[name]=light_metrics(dict(z,known_linear_RGB=reference_map(z['directions'],f['lights']['L1'])))
    rows=[dict(method=a,route=b,scope=c,component=d,**pool_scores(v)) for (a,b,c,d),v in pooled.items()]
    cross=[dict(method=method,component=component,**{k:sum(p[k] for p in v) for k in v[0]})
           for (method,component),v in interactions.items()]
    scalar={}
    for method in ('NeRO','Gate23'):
        obs=[row[method] for row in cameras.values() if row[method]['points']]
        n=sum(v['points'] for v in obs)
        scalar[method]=dict(points=n)
        for key in ('base_color_MAE','base_color_bias','metallic_MAE','metallic_bias'):
            scalar[method][key]=(sum(v['points']*np.asarray(v[key]) for v in obs)/n).tolist() if n else None
    figures(output/f'{endpoint_name}-third.pdf',plot_rows)
    g.write(output/f'{endpoint_name}-comparison.json',dict(cameras=cameras,pooled=rows,light=illumination,
        pooled_scalars=scalar,residual_interactions=cross,
        Gate23_geometry_material_light={k:pool_interactions(v) for k,v in geometry_interactions.items()},
        context='complete recipes with unequal native geometry support'))


def figures(path,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    fig,axes=plt.subplots(len(rows),5,figsize=(8.0,1.54*len(rows)),constrained_layout=True)
    def show(a):
        return np.clip(np.where(a<=.0031308,12.92*a,1.055*np.maximum(a,0)**(1/2.4)-.055),0,1)
    errors=[np.sqrt(np.mean((p-t)**2,axis=1)) for _,t,n,g,_,_ in rows for p in (n,g)]
    scale=Normalize(vmin=0,vmax=.1)
    cmap=plt.get_cmap('magma').copy()
    cmap.set_bad('#cccccc')
    for j,(camera,truth,nero,ambient,common,defined) in enumerate(rows):
        axes[j,0].set_ylabel(f'View {camera}',fontsize=8)
        for ax,rgb in zip(axes[j,:3],(truth,nero,ambient)):
            ax.imshow(show(rgb).reshape(128,128,3))
        image=axes[j,2].images[0]
        rgb=np.asarray(image.get_array()).copy()
        rgb.reshape(-1,3)[~defined]=.8
        image.set_data(rgb)
        for k,ax in enumerate(axes[j,3:]):
            ax.imshow(np.ma.array(errors[2*j+k],mask=~common).reshape(128,128),cmap=cmap,norm=scale)
        for ax in axes[j]:
            ax.set(xticks=[],yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
    for ax,title in zip(axes[0],('Oracle truth','NeRO','Gate 23','NeRO error','Gate 23 error')):
        ax.set_title(title,fontsize=9)
    fig.colorbar(axes[0,-1].images[0],ax=axes[:,3:],label='Linear RGB RMSE',shrink=.55,extend='max')
    fig.savefig(path)
    plt.close(fig)


def verify(f,args,out):
    from experiments.cat_confirmation_render_gate18 import solve as paired
    for name in g.PHASES[:3]:
        require((out/f'{name}-exit-code.txt').read_text().strip()=='0' and
                (out/f'{name}-container-absent.txt').read_text().strip()=='absent','Incomplete phase cleanup '+name)
    require((out/'image-id.txt').read_text().strip()==f['image'] and int((out/'tmux-server.pid').read_text())>1,
            'Detached persistent launch evidence')
    training=valid_training(f,args,out/'train')
    pool=np.load(out/'train/fit-pixels.npy',allow_pickle=False)
    edges=np.memmap(out/'train/fit-indices.bin',dtype='<u4',mode='r')
    require(edges.shape==(51200000,) and len(pool)==training['fitting_points'] and
            np.all(np.diff(pool.astype(np.int64))>0) and pool[-1]<122*NPIX,
            'Fitting inventory or sampled exposure count differs')
    counts=np.zeros(122*NPIX,dtype=np.int64)
    epoch_rows=((len(pool)-1)//512)*512
    for i in range(0,len(edges),epoch_rows):
        chunk=edges[i:i+epoch_rows]
        require(len(np.unique(chunk))==len(chunk),'Duplicate row within a native shuffled exposure pass')
        ix=np.searchsorted(pool,chunk)
        require((ix<len(pool)).all() and np.array_equal(pool[ix],chunk),'Off-support fitting indices')
        counts+=np.bincount(chunk,minlength=len(counts))
    for name,id in training['artifacts'].items():
        g.check(out/'train'/name,id)
    for row in f['evaluation_inputs'].values():
        for name,id in row['files'].items():
            g.check(Path(row['root'])/name,id)
    analysis=out/'analysis'
    analysis.mkdir()
    np.save(analysis/'fitting-counts-by-pixel.npy',counts,allow_pickle=False)
    for step in g.ENDPOINTS:
        endpoint=out/f'held-{step}'
        r=g.read(endpoint/'receipt.json')
        expected=dict(g.context(f,args),phase=f'held-{step}')
        require(all(r.get(k)==v for k,v in expected.items()) and r['cleanup_verified'] and r['status']=='complete'
                and r['training_receipt']==g.item(out/'train/receipt.json') and
                r['checkpoint']==training['checkpoints'][str(step)]['identity'] and r['checkpoint_loads']==1,
                'Incomplete endpoint or wrong checkpoint lineage')
        for name,id in r['artifacts'].items():
            g.check(endpoint/name,id)
        total=0
        work=0
        points=0
        for c in f['splits']['held_view_nvs']:
            native=numbers(endpoint/f'native-{c}.npz')
            z=numbers(endpoint/f'camera-{c}.npz')
            folder=endpoint/f'quadrature-{c}'
            def fetch(ids,grid,kind):
                return numbers(folder/f'{kind}-{grid}.npz')
            state,refined,gates=paired(native['pixels'],fetch,g.ROLES,total,128)
            require(refined==r['cameras'][c]['refined'] and
                    all(np.array_equal(z[k],a) for k,a in state.items()),'Quadrature reassembly differs')
            for role,group in gates.items():
                for component,v in group.items():
                    previous=r['cameras'][c]['convergence'][role][component]
                    require(v['passed'] and previous['passed'],'Invalid component convergence replay')
                    np.testing.assert_allclose([v[k] for k in ('maximum_rgb_difference','relative_l2')],
                        [previous[k] for k in ('maximum_rgb_difference','relative_l2')],rtol=2e-12,atol=2e-14)
            total+=len(refined)
            points+=len(native['pixels'])
            work+=len(native['pixels'])*(256**2+512**2)+len(refined)*(1024**2+2048**2)
            require(np.array_equal(native['full']-native['direct'],native['inner']) and
                    (native['inner']>=-2e-5).all(),'Native inner-light subtraction differs')
        ctr=r['counters']
        require(ctr['independent_shadow_slots']==ctr['independent_BRDF_directions']==work and
                ctr['independent_component_directions']==3*work and ctr['analytic_environment_directions']==2*work and
                ctr['native_shaded_points']==2*points and ctr['native_shadow_slots']==2*points*768,
                'Independent or native direction work differs')
        compare(f,analysis,endpoint)
    project=g.read(input_path(f,'gate23','Final-Ambient-Joint/recovery.json'))
    costs=dict(NeRO=dict(training_seconds=training['wall_seconds'],training_counters=training['counters'],
                        trainable_parameters=training['trainable_parameters'],peak_RSS_bytes=training['peak_RSS_bytes'],
                        peak_cuda_bytes=training['peak_cuda_bytes'],fitting_exposures=51200000,
                        endpoint_evaluation={str(step):{k:r[k] for k in ('wall_seconds','counters','peak_cuda_bytes')}
                         for step in g.ENDPOINTS for r in [g.read(out/f'held-{step}/receipt.json')]}),
               Gate23=dict(training_seconds=project['elapsed_seconds'],training_counters=project['counters'],
                           fitting_exposures=5120000,trainable_parameters=project['trainable_parameters']))
    g.write(analysis/'work-and-runtime.json',costs)
    g.write(analysis/'verification.json',dict(protocol=g.PROTOCOL,status='verified_official_stage2',
        commit=args.commit,authorization_sha256=args.authorization_sha256,freeze_sha256=args.freeze_sha256,
        training=g.item(out/'train/receipt.json'),
        held={str(step):g.item(out/f'held-{step}/receipt.json') for step in g.ENDPOINTS},
        fitting_points=len(pool),effective_fitting_passes=51200000/len(pool),native_pass_rows=epoch_rows,
        reference_integrations=0,
        historical_checkpoint_loads=0,artifacts=g.parent.manifest(analysis,analysis/'verification.json')))
