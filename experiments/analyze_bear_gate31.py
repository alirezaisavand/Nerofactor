"""File-only Bear evaluation in the archived frame and declared image scopes."""
import json
from pathlib import Path

import numpy as np

from audits.bear_gate31 import SIZE
from audits.bell_calibration_e11 import rays
from benchmarks.bear_gate31 import area_samples, pixel_scores, surface_scores
from benchmarks.bell_nero_gate29 import check, item, read, write
from experiments.bear_gate31 import HELD_MASK_ROLE, identity
from experiments.bear_gate31_adapters import APPEARANCE_SIZE, G_KEEP
from experiments.bear_gate31_native import ARM, image, numeric
from experiments.prepare_bear_gate31 import staged_members
from infrastructure.signatures import require


def phase(f,args,batch,name):
    r=read(batch/name/'receipt.json')
    require(all(r.get(k)==v for k,v in identity(f,args,name).items()) and r['status']=='complete'
            and r['mask_policy']==f['mask_policy']
            and r['cleanup_verified'] and (batch/(name+'-exit-code.txt')).read_text().strip()=='0'
            and (batch/(name+'-container-absent.txt')).read_text().strip()=='absent',
            'Unverified Bear phase '+name)
    return r


def summary(x):
    return dict(count=len(x),mean=float(x.mean()) if len(x) else None,
                quantiles=np.quantile(x,[.5,.9,.95,.99]).tolist() if len(x) else None)


def silhouette(ref,pred):
    both=int((ref&pred).sum())
    return dict(raster=int(ref.size),common=both,reference=int(ref.sum()),reconstructed=int(pred.sum()),
                missing=int((ref&~pred).sum()),excess=int((pred&~ref).sum()),
                IoU=both/max(int((ref|pred).sum()),1),precision=both/max(int(pred.sum()),1),
                recall=both/max(int(ref.sum()),1))


def ssim_map(x,y):
    """Unit-range RGB SSIM, uniform 11x11 windows and sample covariance."""
    from scipy.ndimage import uniform_filter
    x,y=np.asarray(x,dtype=np.float64),np.asarray(y,dtype=np.float64)
    require(x.shape==y.shape and x.ndim==3 and x.shape[2]==3,'Expected matching RGB for SSIM')
    def mean(img):
        return uniform_filter(img,size=(11,11,1))
    a,b=mean(x),mean(y)
    q,r,s=((121/120)*(mean(z)-w) for z,w in ((x*x,a*a),(y*y,b*b),(x*y,a*b)))
    return ((2*a*b+.01**2)*(2*s+.03**2))/((a*a+b*b+.01**2)*(q+r+.03**2))


def photo_stats(pred,target,linear_pred,linear_target,alpha,trace,shader):
    from scipy.ndimage import binary_erosion
    require(alpha.shape==trace.shape==shader.shape and not (shader&~trace).any(),'Inconsistent evaluation support')
    predicted=np.clip(pred,0.,1.)
    raw_target=target
    target=np.where(alpha[...,None],target,0.)
    linear_target=np.where(alpha[...,None],linear_target,0.)
    common=alpha&shader
    scopes=dict(common_valid_with_historical_alpha=common,historical_alpha_region=alpha,
                owned_shaded=shader,full_raster=np.ones_like(alpha))
    ssim=ssim_map(target,predicted)
    result={}
    for k,mask in scopes.items():
        z=pixel_scores(predicted,target,mask.ravel())
        keep=binary_erosion(mask,structure=np.ones((11,11),bool))
        z.update(SSIM=float(ssim[keep].mean()) if keep.any() else None,SSIM_window_centers=int(keep.sum()),
                 linear_residual_sum_squared=float(np.square(linear_pred[mask]-linear_target[mask],dtype=np.float64).sum()),
                 linear_target_sum_squared=float(np.square(linear_target[mask],dtype=np.float64).sum()))
        result[k]=z
    return dict(scopes=result,photo_full_raster_unmasked=pixel_scores(
                    predicted,raw_target,np.ones(alpha.size,bool)),support=dict(silhouette(alpha,trace),shaded=int(shader.sum()),
               nonpositive=int((trace&~shader).sum()),unshaded_historical_alpha=int((alpha&~shader).sum()),
               shaded_outside_historical_alpha=int((shader&~alpha).sum())))


def pool_photo(rows):
    pooled={}
    for scope in rows[0]['scopes']:
        records=[x['scopes'][scope] for x in rows]
        n=sum(x['scalars'] for x in records);se=sum(x['residual_sum_squared'] for x in records)
        w=sum(x['SSIM_window_centers'] for x in records)
        le=sum(x['linear_residual_sum_squared'] for x in records)
        lt=sum(x['linear_target_sum_squared'] for x in records)
        pooled[scope]=dict(scalars=n,PSNR_sRGB_unit=float(-10*np.log10(se/n)) if n and se else None,
            perfect=bool(n and not se),SSIM=sum((x['SSIM'] or 0)*x['SSIM_window_centers'] for x in records)/w if w else None,
            SSIM_window_centers=w,linear_RMSE=float(np.sqrt(le/n)) if n else None,
            linear_relative_L2=float(np.sqrt(le/lt)) if lt else None)
    return pooled


def metric_scene(path):
    import open3d as o3
    mesh=o3.io.read_triangle_mesh(str(path))
    vertex=np.asarray(mesh.vertices)
    faces=np.asarray(mesh.triangles)
    require(len(faces)>0 and len(vertex)>0 and np.isfinite(vertex).all(),'Invalid Bear evaluation mesh')
    scene=o3.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene,vertex,faces


def distance(scene,points):
    import open3d as o3
    return np.concatenate([scene.compute_distance(o3.core.Tensor(x.astype(np.float32)),nthreads=4).numpy()
                           for x in np.array_split(points,8)])


def visible(scene,ray):
    import open3d as o3
    out=scene.cast_rays(o3.core.Tensor(ray.astype(np.float32)),nthreads=4)
    return out['t_hit'].numpy(),out['primitive_normals'].numpy()


def signed_visible_normals(reference,candidate,directions,reference_hit,candidate_hit):
    """Keep scan winding. Convert the candidate's inward winding to outward."""
    sn=np.where(reference_hit[:,None],reference,0)
    pn=np.where(candidate_hit[:,None],-candidate,0)
    common=reference_hit&candidate_hit
    facing=np.einsum('ij,ij->i',sn,-directions)>0
    eligible=common&facing
    dot=np.einsum('ij,ij->i',sn[eligible],pn[eligible])
    return sn,pn,np.degrees(np.arccos(np.clip(dot,-1,1))),int((common&~facing).sum())


def geometry(f,selected,data,out):
    reconstruct,v,fv=metric_scene(selected)
    scan,s,fs=metric_scene(check(Path(f['reference_path']),f['reference']))
    count=f['work']['offline']['surface_samples_per_mesh']
    x=area_samples(v,fv,count)
    y=area_samples(s,fs,count)
    dst=distance(scan,x)
    reverse=distance(reconstruct,y)
    np.savez_compressed(out/'surface-distances.npz',reconstructed_to_scan=dst,scan_to_reconstructed=reverse)
    h,w=APPEARANCE_SIZE
    rows={}
    for name,c in f['split']['held_view_nvs']:
        pose,K=data[name]
        o,d=rays(pose,np.diag([w/SIZE[1],h/SIZE[0],1.])@K,h,w)
        tape=np.concatenate((o,d),axis=-1)
        sd,sn=visible(scan,tape)
        pd,pn=visible(reconstruct,tape)
        a=np.isfinite(sd);b=np.isfinite(pd)
        match=a&b
        signed=sd[match]-pd[match]
        sn,pn,angle,excluded=signed_visible_normals(sn,pn,d,a,b)
        np.savez_compressed(out/f'geometry-camera-{c}.npz',reference_depth=sd.reshape(h,w),
                           reconstructed_depth=pd.reshape(h,w),reference_normal=sn.reshape(h,w,3),
                           reconstructed_normal=pn.reshape(h,w,3))
        rows[str(c)]=dict(silhouette(a,b),same_ray_depth_bias_signed_scan_minus_reconstructed=summary(signed),
            same_ray_displacement=summary(abs(signed)),signed_normal_angle_degrees=summary(angle),
            reference_backfacing_excluded=excluded,
            severe_normals_above_45=int((angle>45).sum()),severe_displacement_above_02=int((abs(signed)>.02).sum()))
    return dict(whole_archived_surface=surface_scores(dst,reverse),visible_by_camera=rows,
                normal_convention=dict(reference='as-issued scan winding, front-facing reference eligibility',
                                       reconstructed='negative raw Open3D face normal, no per-view flipping'),
                transform='as-issued identity, normalized units',candidate_extraction='fully-inside raw SDF cell',
                common_rays_mean='same-pixel closest intersections, not registered surface point identities')


def appearance(f,batch,input_root,out):
    from PIL import Image
    from benchmarks.bear_gate31 import srgb_decode
    rows={}
    for name,c in f['split']['held_view_nvs']:
        rgba=input_root/'held_view_nvs/mask'/Path(name).with_suffix('.png')
        target=image(input_root/'held_view_nvs/rgb'/name,APPEARANCE_SIZE)
        with Image.open(rgba) as im:
            h,w=APPEARANCE_SIZE
            alpha=np.asarray(im).reshape(h,2,w,2).mean(axis=(1,3))>=128
        saved=numeric(batch/f'held/{c}-learned/rgb-and-support.npz')
        rec=numeric(batch/f'held/{c}-learned/materials.npz')
        np.testing.assert_allclose(saved['linear_rgb'],saved['linear_diffuse']+saved['linear_specular'],
                                   rtol=2e-6,atol=2e-7)
        row=photo_stats(saved['srgb'],target.astype(float)/255,saved['linear_rgb'],srgb_decode(target),
                        alpha,saved['trace_hit'],saved['shaded'])
        gap=rec['anisotropy_gap'][saved['shaded']]
        row.update(anisotropy_gap=summary(gap),orientation_display_eligible=int((gap>=.1).sum()),
                   integration_SE_RGB=summary(saved['standard_error'][saved['shaded'],0].ravel()))
        for route in f['relighting_views'].get(str(c),[]):
            z=numeric(batch/f'held/{c}-{route}/rgb-and-support.npz')
            require(np.array_equal(z['shaded'],saved['shaded']),'Relighting support changed')
            Image.fromarray(np.uint8(np.rint(255*np.clip(z['srgb'],0,1)))).save(out/f'camera-{c}-{route}.png')
        rows[str(c)]=row
    return dict(per_camera=rows,pooled=pool_photo(list(rows.values())),LPIPS='No pinned local weights; unmeasured',
                region_source=HELD_MASK_ROLE,
                radiometry='unit-range SDR codes with display clipping, inverse sRGB proxy for linear RGB',
                material_truth_available=False,relighting='qualitative, no independent observed targets')


def figure(f,out,batch,held_input,have_appearance,geometry_input=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    names={i:n for n,i in f['split']['held_view_nvs']}
    panel=(5,35,65)
    labels=['Observed','Reference normals','Reconstructed normals','Depth error']
    if have_appearance:
        labels+=['Fitted light','Fixed third light','Principal width gap']
    fig,axes=plt.subplots(3,len(labels),figsize=(2.5*len(labels),8),layout='constrained')
    for row,camera in enumerate(panel):
        z=numeric((geometry_input or out)/f'geometry-camera-{camera}.npz')
        a=z['reference_depth'];b=z['reconstructed_depth'];m=np.isfinite(a)&np.isfinite(b)
        err=np.zeros_like(a)
        err[m]=abs(a[m]-b[m])
        values=[image(held_input/'held_view_nvs/rgb'/names[camera],APPEARANCE_SIZE),
            (z['reference_normal']*.5+.5)*np.isfinite(a)[...,None],
            (z['reconstructed_normal']*.5+.5)*np.isfinite(b)[...,None],np.ma.array(err,mask=~m)]
        if have_appearance:
            saved=numeric(batch/f'held/{camera}-learned/materials.npz')
            with Image.open(out/f'camera-{camera}-third.png') as im:
                values+= [np.clip(saved['rgb_pr'],0,1),np.array(im),saved['anisotropy_gap'].squeeze(-1)]
        for j,value in enumerate(values):
            ax=axes[row,j]
            kw=dict(cmap='magma',vmin=0,vmax=.04) if j==3 else dict(cmap='viridis',vmin=0,vmax=1) if j==6 else {}
            artist=ax.imshow(value,**kw)
            ax.set_xticks([]);ax.set_yticks([])
            if row==0:
                ax.set_title(labels[j])
            if j==0:
                ax.set_ylabel(str(camera))
            if j==3:
                fig.colorbar(artist,ax=ax,fraction=.038,pad=.01)
    fig.savefig(out/'bear-held-comparison.pdf',dpi=175)
    plt.close(fig)


def verify(f,args,batch):
    g=phase(f,args,batch,'geometry_train')
    x=phase(f,args,batch,'geometry_extract')
    require(g['adam_returns']==300000 and g['validation_calls']==g['periodic_saves']==300
            and g['step_1000_gate']['passed'] and g['checkpoint_loads']==x['checkpoint_loads']==1
            and x['SDF_gate']['passed'] and x['work']['SDF_grid_points']==512**3,
            'Bear geometry lifecycle is incomplete')
    for step in G_KEEP:
        check(batch/f'geometry_train/checkpoints/model-step{step}.pth',g['retained_checkpoints'][str(step)])
    mask_log=[json.loads(line) for line in (batch/'geometry_train/mask-components.jsonl').read_text().splitlines()]
    require([z['step'] for z in mask_log]==list(range(20,300001,20)),'Incomplete native mask trajectory')
    candidate=check(batch/'geometry_extract/candidate.ply',x['geometry']['mesh'])
    admin=x['material_handoff']
    require(admin['mask_policy']==f['mask_policy']
            and admin['eligible']==(batch/'geometry_extract/receiving/handoff.json').is_file(),
            'Inconsistent conditional handoff')
    for c,rx in x['inventory'].items():
        require(rx['mesh_hits']==rx['fitting_rows']+rx['nonpositive'] and
                rx['fitting_rows']==rx['recovered_photo_foreground']+rx['excess_positive'],
                'Fitting support accounting failed on '+c)
    root=batch/'held-input'
    readback=read(batch/'held-manifest.json')
    require(all(readback.get(k)==v for k,v in identity(f,args,'held-input').items())
            and readback['mask_role']==HELD_MASK_ROLE,'Detached held stage')
    data=staged_members(root,readback['files'],('held_view_nvs',),f['split'])
    out=batch/'analysis'
    out.mkdir()
    results=dict(identity(f,args,'verify'),geometry=geometry(f,candidate,data,out),
                 handoff=admin,material_status='withheld by geometry support',geometry_topology=x['geometry']['topology_after'],
                 raw_SDF=x['SDF_gate'],support_by_fitting_camera=x['inventory'],
                 geometry_training_witnesses=g['training_witnesses'])
    if admin['eligible']:
        c=phase(f,args,batch,'compatibility')
        a=phase(f,args,batch,'material')
        h=phase(f,args,batch,'held')
        require(c['gate']['passed'] and c['gate']['precision_adequate'] and a['checkpoint_loads']==5
                and h['checkpoint_loads']==1 and len(h['cases'])==f['held_routes'],'Incomplete Bear material phases')
        recovery=read(check(batch/'material'/ARM/'recovery.json',a['material_receipt']))
        require(recovery['optimizer_returns']==10000 and recovery['diffuse_white_in_objective']
                and recovery['historical_arm_initial_parity_verified'],'Unexpected practical Ambient recipe')
        history=batch/'material'/ARM
        require(recovery['scientific_work_complete'] and recovery['cleanup_verified']
                and recovery['physical_tensor_admission']['passed'] and recovery['paired_initial_gate']['passed']
                and recovery['effective_lighting']=='original A directional outer_light MLP'
                and recovery['indirect_illumination']=='identically zero'
                and recovery['trainable_parameters']['inner_light']==0 and recovery['trainable_parameters']['outer_light']==151814
                and recovery['policy']['diffuse_white_prior']==.01
                and [r['step'] for r in recovery['saved_endpoints']]==[0,*f['steps']],
                'Bear Ambient learned-only recipe or evidence is incomplete')
        for name,file_identity in recovery['outputs'].items():
            check(history/name,file_identity)
        handoff=read(batch/'geometry_extract/receiving/handoff.json')
        check(history/'photometric-indices.u32le',
              dict(bytes=5120000*4,sha256=handoff['index_sha256']))
        for file,key,start,end in [('training.jsonl','completed_updates',1,10001),
                                   ('sampling-tapes.jsonl','step',0,10000),('gaussian-tapes.jsonl','step',0,10000)]:
            with (history/file).open() as stream:
                require([json.loads(line)[key] for line in stream]==list(range(start,end)), 'Incomplete '+file)
        from experiments.bell_joint_held_gate20 import numeric_state_hash
        require(numeric_state_hash(numeric(history/'step-10000/outer-light-state.npz'))==
                recovery['learned_light_witnesses'][-1]['outer_sha256'],'Bear learned light state differs')
        results.update(appearance=appearance(f,batch,root,out),material_status='complete',
                       optimizer_exposures=5120000,effective_fit_passes=5120000/admin['pool'],
                       material_validation_trajectory=recovery['saved_endpoints'])
    figure(f,out,batch,root,admin['eligible'])
    results['runtime']={name:read(batch/name/'receipt.json')['wall_seconds'] for name in
                        ('geometry_train','geometry_extract','compatibility','material','held') if (batch/name).exists()}
    write(out/'results.json',results)
    write(batch/'verification.json',dict(identity(f,args,'verify'),status='complete',
              results=item(out/'results.json'),material_executed=admin['eligible'],
              artifacts={p.relative_to(batch).as_posix():item(p) for p in sorted(batch.rglob('*'))
                         if p.is_file() and not p.is_symlink() and p.name not in
                         ('host-console.txt','verify-console.txt','host-exit-code.txt','verify-exit-code.txt')}))
