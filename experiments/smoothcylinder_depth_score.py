"""Depth-only reference and held scoring for Smoothcylinder. No training inputs."""
import numpy as np

from experiments.audit_smoothcylinder_transfer import SIZE

SCALE = 7.5
REGIONS = ('sidewall','top_cap','bottom_cap','rim_band','unclassified')


def depth_reference(raw,pose,k):
    """Use depth discontinuity guards for normals and leave missing normals undefined."""
    y,x=np.indices(raw.shape)
    z=raw.astype(np.float64)*(SCALE/65535)
    support=raw<65535
    x=(x+.5-k[0,2])/k[0,0]
    y=(y+.5-k[1,2])/k[1,1]
    v=np.stack((x,y,np.ones_like(x)),axis=-1)
    xyz=(v*z[...,None]-pose[:,3])@pose[:,:3]
    normals=np.full(xyz.shape,np.nan,dtype=np.float32)
    inner=(slice(2,-2),slice(2,-2))
    delta_x=xyz[2:-2,4:]-xyz[2:-2,:-4]
    delta_y=xyz[4:,2:-2]-xyz[:-4,2:-2]
    n=np.cross(delta_x,delta_y)
    length=np.linalg.norm(n,axis=-1)
    good=support[inner].copy()
    for sl in ((slice(2,-2),slice(4,None)),(slice(2,-2),slice(None,-4)),
               (slice(4,None),slice(2,-2)),(slice(None,-4),slice(2,-2))):
        good &= support[sl] & (abs(z[inner]-z[sl])<=.015)
    good &= length>1e-12
    n[good]/=length[good,None]
    view=(v@pose[:,:3])[inner]
    # Visible outward side, away from poorly conditioned grazing configurations.
    face=np.einsum('ijk,ijk->ij',n,view)
    normals[inner][good & (abs(face)>=.2)]=n[good & (abs(face)>=.2)] * -np.sign(face[good & (abs(face)>=.2),None])
    radius=np.linalg.norm(xyz[...,:2],axis=-1)
    height=xyz[...,2]
    bands = (support & (abs(radius-.298)<.003) & (abs(height)<.285),
             support & (abs(height-.300)<.003) & (radius<.283),
             support & (abs(height+.300)<.003) & (radius<.283),
             support & (abs(abs(height)-.300)<=.015) & (abs(radius-.298)<=.015))
    regions=dict(zip(REGIONS,(*bands,support & ~np.logical_or.reduce(bands))))
    return support,z,normals,regions


def metrics(target,prediction,regions):
    from experiments.score_sphere_nero import stats
    support,z,normal=target
    hit,axial,predicted_normal=prediction
    result={}
    overall=np.ones_like(support,dtype=bool)
    for key,domain in [('all',overall),*regions.items()]:
        reference=domain & support
        paired=reference & hit
        normals=paired & np.isfinite(normal).all(axis=-1) & np.isfinite(predicted_normal).all(axis=-1)
        diff=axial[paired]-z[paired]
        angles=np.degrees(np.arccos(np.clip(np.sum(normal[normals]*predicted_normal[normals],axis=-1),-1,1)))
        result[key]=dict(reference=int(reference.sum()),valid_reference_normals=int((reference & np.isfinite(normal).all(axis=-1)).sum()),
                         paired=int(paired.sum()),qualified_normals=int(normals.sum()),missed=int((reference&~hit).sum()),
                         axial_signed=stats(diff),axial_absolute=stats(abs(diff)),angle=stats(angles))
    fp=int((hit&~support).sum())
    tp=result['all']['paired']
    fn=result['all']['missed']
    result['all'].update(fp=fp,IoU=tp/(tp+fp+fn) if tp+fp+fn else None,
                         precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None)
    return result


def score(f,args,root,load_meshes):
    from pathlib import Path
    import open3d as o3d
    from PIL import Image
    from benchmarks import bell_nero_gate29 as gate
    from benchmarks.bell_geometry_gate102 import topology
    from benchmarks import sphere_pair as pair
    from experiments import score_sphere_nero as old, sphere_replication_metrics as orientation
    from infrastructure.signatures import require

    import os
    import statistics
    require(not os.environ.get('CUDA_VISIBLE_DEVICES') and len(os.sched_getaffinity(0))==4
            and np.__version__==f['scoring']['numpy'] and o3d.__version__==f['scoring']['open3d'],
            'Smoothcylinder host CPU runtime differs')
    threads=f['scoring']['cpu_threads']
    geometry={}
    classification={}
    for name,v,t,_ in load_meshes(f,args,root):
        model,keep=old.scene(o3d,v,t,threads)
        if model is None:
            geometry[name]=(model,None)
            classification[name]=dict(empty=True,cameras={})
            continue
        counts,labels,_=topology(v,t[keep])
        arm,step,_=name.rsplit('-',2)
        raw=np.load(root/arm/'evaluate'/step/'raw-SDF-grid.npy',mmap_mode='r',allow_pickle=False)
        signs,qualification=orientation.outward_signs(v,t[keep],labels,raw,f['scoring']['orientation'])
        geometry[name]=(model,signs)
        classification[name]=dict(empty=False,topology=counts,orientation=qualification,cameras={})
    pixels=np.arange(SIZE**2)
    work=0
    held_matches={}
    poses=gate.read(gate.check(Path(f['held_calibration']['path']),f['held_calibration']['identity']))
    for i in pair.HELD:
        pose,k=map(np.asarray,poses[str(i)])
        name=f'depth/Image{i:04}.png'
        with Image.open(gate.check(Path(f['input_root'])/name,f['held_depth'][name])) as im:
            valid,depth,normal,regions=depth_reference(np.asarray(im),pose,k)
        origin,direction=pair.primary(pose,k,pixels)
        rays=np.column_stack((np.broadcast_to(origin,direction.shape),direction)).astype('f4')
        factor=(direction@pose[2,:3]).reshape(SIZE,SIZE)
        predictions={}
        for name,(db,signs) in geometry.items():
            require(work+len(rays)<=f['scoring']['primary_ray_slots'],'Depth scoring ray cap')
            d,n,ids=old.cast(db,rays,o3d,threads)
            work+=len(rays)
            hit=np.isfinite(d)
            if n is None:
                normal_out=np.full((SIZE,SIZE,3),np.nan,np.float32)
            else:
                sign=signs[ids[hit]]
                n[hit]*=sign[:,None]
                n[np.flatnonzero(hit)[sign==0]]=np.nan
                normal_out=n.reshape(SIZE,SIZE,3)
            pred=(hit.reshape(SIZE,SIZE),d.reshape(SIZE,SIZE)*factor,normal_out)
            predictions[name]=pred
            classification[name]['cameras'][str(i)]=metrics((valid,depth,normal),pred,regions)
        for step in (50000,150000,300000):
            pair_fields={a:predictions[f'{a}-{step}-shared'] for a in ('N-A','T-A')}
            common=valid & pair_fields['N-A'][0] & pair_fields['T-A'][0]
            common_normal=common & np.isfinite(normal).all(axis=-1)
            for _,_,array in pair_fields.values():
                common_normal &= np.isfinite(array).all(axis=-1)
            held_matches.setdefault(str(step),{})[str(i)]={a:dict(
                abs_depth=old.stats(abs(fields[1][common]-depth[common])),
                normal=old.stats(np.degrees(np.arccos(np.clip(np.sum(fields[2][common_normal]*normal[common_normal],axis=-1),-1,1)))))
                for a,fields in pair_fields.items()}
    table={}
    for name,entry in classification.items():
        rows=[r['all'] for r in entry['cameras'].values()]
        tp,fp,fn=(sum(r[k] for r in rows) for k in ('paired','fp','missed'))
        med=[r['axial_absolute']['percentiles']['median'] for r in rows if r['paired']]
        tail=[r['angle']['percentiles']['p95'] for r in rows if r['qualified_normals']]
        table[name]=dict(IoU=tp/(tp+fp+fn),paired=tp,missed=fn,excess=fp,
                         median_camera_depth_abs_median=statistics.median(med) if len(med)==len(rows) else None,
                         normal_p95=statistics.median(tail) if len(tail)==len(rows) else None)
    common={}
    for step,cameras in held_matches.items():
        common[step]={}
        for arm in ('N-A','T-A'):
            per=[c[arm] for c in cameras.values()]
            err=[x['abs_depth']['percentiles']['median'] for x in per if x['abs_depth']['count']]
            common[step][arm]=dict(depth_median=statistics.median(err) if len(err)==len(pair.HELD) else None,
                                   pixels=sum(x['abs_depth']['count'] for x in per))
    a,b=(common['300000'][arm]['depth_median'] for arm in ('N-A','T-A'))
    ia,ib=(table[f'{arm}-300000-shared']['IoU'] for arm in ('N-A','T-A'))
    def decide():
        if a is None or b is None:
            return 'inconclusive'
        margin=max(f['scoring']['registration_floor'],f['scoring']['common_depth_relative_margin']*a)
        if b>a+margin or ib<ia-f['scoring']['background_iou_harm']:
            return 'harmful'
        return 'promising' if b<a-margin else 'inconclusive'
    gate.write(root/'depth-verification.json',dict(meshes=classification,common_held=held_matches,
               primary_ray_slots=work,trajectory=table,common_depth=common,decision=decide()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(7,3),layout='constrained')
    for arm in ('N-A','T-A'):
        values=[common[str(step)][arm]['depth_median'] for step in (50000,150000,300000)]
        iou=[table[f'{arm}-{step}-shared']['IoU'] for step in (50000,150000,300000)]
        for ax,series,label in zip(axes,[values,iou],['Common held depth error','Pooled held IoU']):
            ax.plot([50,150,300],series,'-o',label=arm)
            ax.set(xlabel='Updates (thousands)',ylabel=label)
    axes[0].legend()
    fig.savefig(root/'depth-trajectory.png',dpi=200)
    require(sum((root/name).stat().st_size for name in ('depth-verification.json','depth-trajectory.png'))<=f['scoring']['output_bytes'],
            'Depth scoring output cap')
