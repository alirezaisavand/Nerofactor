"""Read verified Sphere arrays and score meshes on CPU. No model or RGB rendering."""
import copy
import os
from pathlib import Path
from time import monotonic

import numpy as np

from benchmarks import bell_nero_gate29 as gate
from benchmarks import sphere_nero_baseline as b
from benchmarks import sphere_pair as pair
from benchmarks.bell_geometry_e11 import mesh_arrays
from infrastructure.signatures import require


def lines(path):
    import json
    return [json.loads(row) for row in path.read_text().splitlines()]


def divergence(a,c):
    different=np.flatnonzero(np.any(a!=c,axis=-1))
    return dict(differing_updates=len(different),
                first_update=int(different[0])+1 if len(different) else None,
                last_update=int(different[-1])+1 if len(different) else None)


def replay_rays(root,work):
    ledger=np.memmap(root/'ray-and-rng.sha256',mode='r',dtype=np.uint8,
                     shape=(work['updates'],3,32))
    require((root/'ray-and-rng.sha256').stat().st_size==ledger.size,'Detached ray and RNG ledger')
    import hashlib
    step=0
    for seq in range(1,work['shuffle_permutations']+1):
        order=np.load(root/f'composed-ray-order-{seq}.npy',mmap_mode='r',allow_pickle=False)
        require(order.shape==(len(pair.FIT)*pair.SIZE**2,) and order.dtype==np.dtype('<i4')
                and int(order.min())==0 and int(order.max())==len(order)-1,'Native ray inventory differs')
        # Replay the original shuffle boundary, including its unused last complete batch.
        for start in range(0,len(order)-512,512):
            if step==work['updates']:
                break
            digest=np.frombuffer(hashlib.sha256(order[start:start+512]).digest(),dtype=np.uint8)
            require(np.array_equal(digest,ledger[step,0]),'Actual native ray stream differs from composition')
            step+=1
    require(step==work['updates'],'Incomplete ray replay')
    return ledger


def compare_pair(f,args,root,write=True):
    observations={}
    streams=[]
    for arm in b.ARMS:
        train=root/arm/'train'
        receipt=b.completed_training(f,arm_args(args,arm),train)
        require(receipt['observed_ray_batches']==f['work']['updates']
                and receipt['observed_shuffles']==f['work']['shuffle_permutations'],'Native observer count differs')
        streams.append(replay_rays(train,f['work']))
        compact='replication' in f['scoring']
        if compact:
            require((train/'validation.jsonl').stat().st_size<=1024**2,'Oversized replication validation log')
        validation=lines(train/'validation.jsonl')
        if compact:
            require(all(row['metrics']['psnr']['mean']==row['PSNR'] for row in validation),
                    'Detached replication validation PSNR')
        stability=lines(train/'initial-stability.jsonl')
        require([r['step'] for r in validation]==list(range(5000,300001,5000))
                and [r['step'] for r in stability]==list(range(1000)), 'Incomplete optimization diagnostics')
        observations[arm] = dict(initializer=receipt['initializer'], validation=validation,
            stability=dict(inner_eligible=sum(r['inner_count']>0 for r in stability),
                inner_active=sum(r['inner_positive']>0 for r in stability),
                inner_denominator_active=sum(r['inner_denominator_active'] for r in stability),
                outer_eligible=sum(r['outer_count']>0 for r in stability),
                outer_active=sum(r['outer_positive']>0 for r in stability),
                outer_denominator_active=sum(r['outer_denominator_active']>0 for r in stability)),
            wall_seconds=receipt['wall_seconds'], peak_RSS_bytes=receipt['peak_RSS_bytes'],
            peak_cuda_allocated_bytes=receipt['peak_cuda_allocated_bytes'])
    require(observations['N-I']['initializer']==observations['N-A']['initializer'],'Matched initialization failed')
    if 'discovery_initializer' in f:
        require(observations['N-I']['initializer']!=f['discovery_initializer'],
                'Replication initializer matches the archived discovery arm')
    result=dict(arms=observations,stream_comparison={
        k:divergence(streams[0][:,i],streams[1][:,i]) for i,k in enumerate(('rays','cpu_rng','cuda_rng'))})
    if write:
        gate.write(root/'training-comparison.json',result)
    return result


def arm_args(args,arm):
    bound=copy.copy(args)
    bound.arm=arm
    return bound


def stats(x):
    if not len(x):
        return dict(count=0)
    return dict(count=len(x),mean=float(np.mean(x)),std=float(np.std(x)),
                min=float(np.min(x)),max=float(np.max(x)),percentiles=dict(zip(
                    ('p01','p05','median','p95','p99'),map(float,np.percentile(x,[1,5,50,95,99])))))


def scene(o3d,v,t,nthreads):
    area=np.linalg.norm(np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]),axis=1)
    keep=area>0
    if not keep.any():
        return None,keep
    db=o3d.t.geometry.RaycastingScene(nthreads=nthreads)
    db.add_triangles(v.astype(np.float32),t[keep].astype(np.uint32))
    return db,keep


def cast(db,rays,o3d,nthreads):
    if db is None:
        return np.full(len(rays),np.inf,np.float32),None,None
    ret=db.cast_rays(o3d.core.Tensor(rays),nthreads=nthreads)
    return tuple(ret[k].numpy() for k in ('t_hit','primitive_normals','primitive_ids'))


def pixel_metrics(ref,candidate,direction,normal_signs=None):
    depth,normal,_=ref
    d,n,primitive=candidate
    hit=np.isfinite(depth)
    predicted=np.isfinite(d)
    paired=hit&predicted
    tp,fp,fn=int(paired.sum()),int((predicted&~hit).sum()),int((hit&~predicted).sum())
    dz=(d[paired]-depth[paired])*direction[paired]
    if tp:
        dots=np.sum(n[paired]*normal[paired],axis=1)
        if normal_signs is not None:
            signs=normal_signs[primitive[paired]]
            dots=(dots*signs)[signs!=0]
        angle=np.degrees(np.arccos(np.clip(dots,-1,1)))
    else:
        angle=np.empty(0)
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn),IoU=tp/(tp+fp+fn),axial_signed=stats(dz),
                axial_absolute=stats(abs(dz)),range_absolute=stats(abs(d[paired]-depth[paired])),
                signed_normal_angle=stats(angle),undefined_normal=tp-len(angle),above_45=int((angle>45).sum()),above_90=int((angle>90).sum()))


def distance(db,pts,o3d,threads):
    if db is None:
        return None,None
    closest=db.compute_closest_points(o3d.core.Tensor(pts.astype('f4')),nthreads=threads)
    points=closest['points'].numpy()
    return np.linalg.norm(points-pts,axis=1), closest['primitive_ids'].numpy()


def area_sample(v,t,count,seed):
    from benchmarks.bear_gate31 import area_samples
    return area_samples(v,t,count,seed)


def score_surface(a,b,diagonal,thresholds):
    if a is None or b is None or not len(a) or not len(b):
        return None
    fscore={}
    for threshold in thresholds:
        p,r=float(np.mean(a<=diagonal*threshold)),float(np.mean(b<=diagonal*threshold))
        fscore[str(threshold)]=dict(precision=p,recall=r,F=2*p*r/(p+r) if p+r else 0.)
    return dict(predicted_to_reference=stats(a),reference_to_predicted=stats(b),
                E=float((a.mean()+b.mean())/(2*diagonal)),fscore=fscore)


def sampling_bound(distances,count,maximum,alpha):
    """Empirical Bernstein mean bound for one IID area-weighted direction."""
    sigma2=distances['std']**2*count/(count-1)
    factor=np.log(2/alpha)
    require(distances['max']<=maximum,'Distance outside declared sampling bound')
    return float(np.sqrt(2*sigma2*factor/count)+7*maximum*factor/(3*(count-1)))


def load_meshes(f,args,root):
    from experiments.verify_bell_nero_gate29 import verify_fields
    from experiments.bell_nero_gate29_evaluate import official_summary
    from experiments.bell_geometry_gate11_evaluate import p as inherited
    from experiments.evaluate_bell_geometry_gate25 import verify_empty
    from scientific_variants.geometry_tensor_ide_v1 import bind_method

    outside=np.load(gate.check(Path(f['outside_mask_path']),f['outside_mask']),allow_pickle=False,mmap_mode='r')
    valid,partial=inherited.policy.domain_cells(outside)
    verify_capture=bind_method(verify_fields,[
        ("'official-nero-300000.ply'", "('official-nero-%d.ply'%row['step'])")])
    for arm in b.ARMS:
        train=root/arm/'train'
        directory=root/arm/'evaluate'
        receipt=gate.read(directory/'evaluation.json')
        trained=gate.read(train/'training.json')
        expected=b.context(f,arm_args(args,arm),'evaluate')
        require(all(receipt.get(k)==v for k,v in expected.items()) and receipt['status']=='complete'
                and receipt['cleanup_verified'] and receipt['checkpoint_loads']==3
                and receipt['training_receipt']==gate.item(train/'training.json')
                and [x['step'] for x in receipt['steps']]==list(b.STEPS),'Detached evaluation receipt')
        for name,item in receipt['artifacts'].items():
            gate.check(directory/name,item)
        for row in receipt['steps']:
            step=row['step']
            key=str(step)
            identity=trained['endpoint_checkpoint'] if step==300000 else trained['kept'][key]
            state=trained['endpoint_network_sha256'] if step==300000 else trained['retained_network_sha256'][key]
            require(row['checkpoint']==identity and row['network_sha256']==state,'Detached captured endpoint')
            folder=directory/key
            verify_capture(folder,row,outside)
            require(row['MC_attempts']==row['MC_returns']==1,'Detached common extraction cadence')
            if row.get('no_supported_surface'):
                verify_empty(row,folder,valid,partial)
            else:
                voxel=np.load(folder/'raw-voxel-vertices.npy',allow_pickle=False)
                faces=np.load(folder/'raw-faces.npy',allow_pickle=False)
                keep,reason,possible,supported=inherited.policy.face_domain(voxel,faces,valid,partial)
                with np.load(folder/'face-domain.npz',allow_pickle=False) as z:
                    require(all(np.array_equal(z[k],v) for k,v in dict(
                        retained=keep,reason=reason,possible_cells=possible,supported_cells=supported).items()),
                        'Shared support replay differs')
                cv,ct,*_=inherited.policy.numerical_cleanup(voxel/511*2-1,faces,keep)
                v,t=mesh_arrays(gate.check(folder/'candidate.ply',row['mesh']))
                require(np.array_equal(cv,v) and np.array_equal(ct,t),'Shared mesh replay differs')
            for policy in ('official','shared'):
                if policy=='official':
                    with np.load(folder/'official-processed.npz',allow_pickle=False) as z:
                        v,t=z['vertices'],z['faces']
                elif row.get('no_supported_surface'):
                    v,t=np.empty((0,3),np.float32),np.empty((0,3),np.int32)
                else:
                    v,t=mesh_arrays(folder/'candidate.ply')
                require(np.isfinite(v).all() and (abs(v)<=1.000001).all() and len(t)<=4000000,'Invalid geometry metric input')
                yield f'{arm}-{row["step"]}-{policy}', v.astype(np.float32),t,official_summary(v,t)


def verify(f,args,root):
    output=root/'analysis'
    output.mkdir()
    result=compare_pair(f,args,root,write=False)
    if 'replication' in f['scoring']:
        require((root/'training-comparison.json').stat().st_size<=1024**2,'Oversized compact paired verification')
    require(result==gate.read(root/'training-comparison.json'),'Detached pre-extraction paired verification')
    replication=f['scoring'].get('replication')
    roles=f.get('material_to_arm',dict(isotropic='N-I',anisotropic='N-A'))
    return score_geometry(f,args,root,output,result,roles,
                          dent_threshold=replication['dent_threshold'] if replication else None)


def score_geometry(f,args,root,output,result,material_to_arm, *, dent_threshold=None):
    import open3d as o3d
    from benchmarks.bell_geometry_gate102 import topology
    start=monotonic()
    policy=f['scoring']
    replication=policy.get('replication')
    if replication:
        from importlib.metadata import version
        from experiments import sphere_replication_metrics as prospective
        require(all(version(package)==replication[package] for package in ('scipy','trimesh')),
                'Unexpected replication geometry numeric packages')
        require(f['material_to_arm']==material_to_arm=={'isotropic':'N-I','anisotropic':'N-A'},
                'Unexpected replication material role mapping')
    require(np.__version__==policy['numpy'] and o3d.__version__==policy['open3d'],'CPU scoring runtime differs')
    threads=policy['cpu_threads']
    require(not os.environ.get('CUDA_VISIBLE_DEVICES') and
            len(os.sched_getaffinity(0))==threads,'Expected bounded CPU scoring')
    for phase in b.PHASES[:-1]:
        require((root/f'{phase}-exit-code.txt').read_text().strip()=='0','Incomplete phase exit record')
        if '/' in phase:
            require((root/f'{phase}-container-absent.txt').read_text().strip()=='absent',
                    'Native phase cleanup missing')
    ref=gate.check(Path(f['reference']['path']),f['reference']['identity'])
    with np.load(ref,allow_pickle=False) as z:
        rv,rt=z['vertices'].astype('f4'),z['faces']
    reference,keep=scene(o3d,rv,rt,threads)
    require(keep.all(),'Invalid reference triangles')
    diag=float(np.linalg.norm(np.ptp(rv.astype(float),axis=0)))
    radii=np.linalg.norm(rv.astype(float),axis=1)
    radius=float(np.median(radii))
    triangles=rv[rt].astype(float)
    cross=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    inscribed=float(np.min((cross*triangles[:,0]).sum(1)/np.linalg.norm(cross,axis=1)))
    reference_floor=max(abs(inscribed-radius),float(abs(radii-radius).max()))/diag
    models={}
    oriented={}
    topology_cache={}
    shells={}
    if replication:
        require((np.einsum('ij,ij->i',cross,triangles.mean(1))>0).all(),
                'Reference normals must point away from the certified Sphere center')
        ref_shell=prospective.shell(rv,rt,topology(rv,rt)[0],replication['distance_tolerance'])
        require(ref_shell['encloses_origin'],'Reference Sphere failed closed-shell witness')
    for name,v,t,inventory in load_meshes(f,args,root):
        db,nonzero=scene(o3d,v,t,threads)
        models[name]=(v,t[nonzero],db)
        result.setdefault('geometry',{})[name]=dict(extraction=inventory,zero_area_excluded=int((~nonzero).sum()),
                                                  cameras={})
        if replication and db is not None:
            oriented_faces=t[nonzero]
            counts,labels,edges=topology(v,oriented_faces)
            topology_cache[name]=(counts,labels,edges)
            arm,step,_=name.rsplit('-',2)
            field=np.load(root/arm/'evaluate'/step/'raw-SDF-grid.npy',allow_pickle=False,mmap_mode='r')
            signs,orientation=prospective.outward_signs(v,oriented_faces,labels,field,replication)
            oriented[name]=signs
            result['geometry'][name]['normal_orientation']=orientation
            shells[name]=prospective.shell(v,oriented_faces,counts,replication['distance_tolerance'])
    visible_faces=np.zeros(len(rt),bool)
    pixels=np.arange(pair.SIZE**2)
    rays_used=0
    ray_cap=policy['primary_ray_slots']
    for i,p,k in pair.calibration():
        org,direction=pair.primary(p,k,pixels)
        rays=np.column_stack((np.broadcast_to(org,direction.shape),direction)).astype('f4')
        require(rays_used+(1+len(models))*len(rays)<=ray_cap,'CPU primary ray cap')
        target=cast(reference,rays,o3d,threads)
        rays_used+=len(rays)
        if i in pair.FIT:
            visible_faces[target[2][np.isfinite(target[0])]]=True
        for name,(_,_,model) in models.items():
            row=pixel_metrics(target,cast(model,rays,o3d,threads),direction@p[2,:3],oriented.get(name))
            result['geometry'][name]['cameras'][str(i)]=row
            rays_used+=len(rays)
    count=policy['surface_samples']
    seeds=policy['sampling_seeds']
    # Keep the identical area draw for both policies and arms. Visibility is a
    # property of the reference triangle hit by the fitting-camera raster.
    ref_samples=[area_sample(rv,rt,count,seed) for seed in seeds]
    ref_visible=[visible_faces[distance(reference,x,o3d,threads)[1]] for x in ref_samples]
    distance_queries=len(seeds)*count
    brute_tests=0
    for name,(v,t,db) in models.items():
        row=result['geometry'][name]
        totals={}
        for ids,name_split in ((pair.FIT,'fit'),(pair.VAL,'validation'),(pair.HELD,'held')):
            cameras=[row['cameras'][str(i)] for i in ids]
            tp,fp,fn=(sum(c[key] for c in cameras) for key in ('tp','fp','fn'))
            totals[name_split]=dict(tp=tp,fp=fp,fn=fn,IoU=tp/(tp+fp+fn),
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn))
        row['support']=totals
        row['empty']=db is None
        if db is None:
            continue
        topology_counts,labels,_=topology_cache[name] if name in topology_cache else topology(v,t)
        area=np.linalg.norm(np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]),axis=1)/2
        vertex_radius=np.linalg.norm(v[t],axis=2)
        component_min=np.full(len(np.unique(labels)),np.inf)
        component_max=np.zeros_like(component_min)
        np.minimum.at(component_min,labels,vertex_radius.min(1))
        np.maximum.at(component_max,labels,vertex_radius.max(1))
        np.savez(output/f'{name}-components.npz',face_component=labels,faces=np.bincount(labels),
                 area=np.bincount(labels,weights=area),min_vertex_radius=component_min,
                 max_vertex_radius=component_max)
        row['topology']=topology_counts
        row['passes']=[]
        if replication:
            pad=replication['distance_tolerance']
            forward=prospective.distance_range(shells[name],ref_shell,rv[rt[0,0]],pad)
            backward=prospective.distance_range(ref_shell,shells[name],v[t[0,0]],pad)
            row['distance_ranges']=dict(predicted_to_reference=forward,reference_to_predicted=backward,
                                        source_shell=shells[name])
        for seed,x,seen in zip(seeds,ref_samples,ref_visible):
            require(distance_queries+2*count<=policy['distance_query_slots'],'CPU nearest-surface cap')
            y=area_sample(v,t,count,seed)
            a,ids=distance(reference,y,o3d,threads)
            reverse,_=distance(db,x,o3d,threads)
            distance_queries+=2*count
            if replication:
                require(float(a.max())<=forward[0] and float(reverse.max())<=backward[0],
                        'Observed distance exceeds deterministic range bound')
                if seed==seeds[0] and name.endswith('-300000-shared'):
                    probes=replication['distance_probe_count']
                    require(brute_tests+probes*(len(rt)+len(t))<=replication['max_brute_triangle_tests'],
                            'Exceeded archived-mesh numeric probe work')
                    row['distance_probe']=dict(
                        predicted_to_reference=prospective.distance_probe(y,a,rv,rt,probes,pad),
                        reference_to_predicted=prospective.distance_probe(x,reverse,v,t,probes,pad))
                    brute_tests+=probes*(len(rt)+len(t))
            np.savez(output/f'{name}-seed{seed}.npz',predicted_to_reference=a,reference_to_predicted=reverse,
                     ref_fitting_visible=seen,pred_nearest_ref_fitting_visible=visible_faces[ids],
                     predicted_radii=np.linalg.norm(y,axis=1))
            row['passes'].append(dict(seed=seed,whole=score_surface(a,reverse,diag,policy['fscore_diagonal_fractions']),
                fitting_visible=score_surface(a[visible_faces[ids]],reverse[seen],diag,policy['fscore_diagonal_fractions']),
                radius_bias_about_origin=stats(np.linalg.norm(y,axis=1)-radius)))
            if dent_threshold is not None and seed==seeds[0]:
                row['inward_deformation']=dent_summary(y,radius,visible_faces[ids],float(np.sum(area)),
                                                       dent_threshold)
    primary=primary_decision(result['geometry'],material_to_arm,policy,diag,reference_floor)
    result['material_to_arm']=material_to_arm
    result.update(primary=primary,primary_rays=rays_used,distance_queries=distance_queries,
        reference=dict(diagonal=diag,radius=radius,faceting_uncertainty_normalized=reference_floor,
                       visible_faces=int(visible_faces.sum()),faces=len(rt)),
        seconds=monotonic()-start,
        context=dict(commit=args.commit,freeze_sha256=args.freeze_sha256,authorization_sha256=args.authorization_sha256))
    if replication:
        result['distance_numeric_probe_triangle_tests']=brute_tests
        result['reference_shell']=ref_shell
        result['reference']['faceting_deviation_normalized']=result['reference'].pop('faceting_uncertainty_normalized')
    require(sum(p.stat().st_size for p in output.iterdir())<policy['output_bytes'],'Scoring output cap')
    result['artifacts']=gate.manifest(output,output/'verification.json')
    gate.write(output/'verification.json',result)


def primary_decision(geometry,material_to_arm,policy,diag,reference_floor):
    count=policy['surface_samples']
    require(set(material_to_arm)=={'isotropic','anisotropic'} and set(material_to_arm.values())==set(b.ARMS),
            'Invalid Sphere material role mapping')
    arms=[material_to_arm[m] for m in ('isotropic','anisotropic')]
    i,a=[geometry[f'{arm}-300000-shared'] for arm in arms]
    replication=policy.get('replication')
    if i['empty'] or a['empty']:
        primary=dict(outcome='empty_endpoint',empty={arm:r['empty'] for arm,r in zip(arms,(i,a))})
        if replication:
            primary['teacher_fitting_supported']=False
    else:
        ip,ap=[[x['whole'] for x in row['passes']] for row in (i,a)]
        spread=sum(abs(rows[0]['E']-rows[1]['E']) for rows in (ip,ap))
        directions=('predicted_to_reference','reference_to_predicted')
        if replication:
            terms=[sampling_bound(item[key],count,row['distance_ranges'][key][0],replication['global_family_alpha']/4)
                   for item,row in ((ip[0],i),(ap[0],a)) for key in directions]
            bound=sum(terms)/(2*diag)
            numeric=2*replication['distance_tolerance']/diag
            epsilon=numeric+max(bound,spread*policy['repeat_difference_multiplier'])
        else:
            # The discovery protocol used the full extraction cube.
            terms=[sampling_bound(item[key],count,2*np.sqrt(3)+1e-5,policy['sampling_family_alpha']/4)
                   for item in (ip[0],ap[0]) for key in directions]
            bound=sum(terms)/(2*diag)
            epsilon=reference_floor+max(bound,spread*policy['repeat_difference_multiplier'])
        margin=max(policy['relative_penalty']*ip[0]['E'],policy['uncertainty_multiplier']*epsilon)
        delta=ap[0]['E']-ip[0]['E']
        depth=lambda row: [c['axial_absolute']['percentiles']['p95'] for k,c in row['cameras'].items()
                          if int(k) in pair.HELD and c['axial_absolute']['count']]
        ad,idepth=depth(a),depth(i)
        corroboration=dict(depth_p95=bool(ad and idepth and np.median(ad)>np.median(idepth)),
           completeness=ap[0]['reference_to_predicted']['mean']>ip[0]['reference_to_predicted']['mean'],
           silhouette=a['support']['held']['IoU']<i['support']['held']['IoU'])
        primary=dict(outcome='penalty_screen_positive' if delta>margin and any(corroboration.values())
                     else 'penalty_screen_inconclusive',E_I=ip[0]['E'],E_A=ap[0]['E'],delta=delta,
                     margin=margin,epsilon_E=epsilon,sampling_repeat_spread=spread,sampling_bound_normalized=bound,
                     corroboration=corroboration)
        if replication:
            from experiments.sphere_replication_metrics import localized_decision
            local=localized_decision(i['inward_deformation'],a['inward_deformation'],replication)
            global_pass=primary['outcome']=='penalty_screen_positive'
            inversion=-delta>max(policy['relative_penalty']*ip[0]['E'],policy['uncertainty_multiplier']*epsilon)
            primary.update(localized=local,distance_numeric_allowance=numeric,
                           reference_faceting_context_only=reference_floor,
                           teacher_fitting_supported=global_pass or (local['passed'] and not inversion),
                           practical_reverse_global_gap=inversion)
    return primary


def dent_summary(points,radius,visible,area,threshold):
    """Area-uniform vertex-free samples, visibility assigned via nearest reference triangle."""
    inward=radius-np.linalg.norm(points,axis=1)
    selected=inward>=threshold
    extent={}
    for name,support in (('all',np.ones(len(points),bool)),('fitting_visible',visible),
                         ('less_observed',~visible)):
        region=selected&support
        # All samples are area-uniform on the reconstructed mesh. Each
        # report includes both the full-surface and support denominators.
        extent[name]=dict(count=int(region.sum()), support=int(support.sum()),
                          reconstructed_area_estimate=area*float(region.mean()),
                          fraction_of_support=float(region.sum()/support.sum()) if support.any() else None,
                          inward_depth=stats(inward[region]),
                          min_xyz=points[region].min(0).tolist() if region.any() else None,
                          max_xyz=points[region].max(0).tolist() if region.any() else None)
    x,y,z=points.T
    lon=np.degrees(np.arctan2(y,x))
    lat=np.degrees(np.arctan2(z,np.hypot(x,y)))
    bins=[np.linspace(-180,180,37),np.linspace(-90,90,19)]
    grids={}
    for name,selection in (('support',np.ones(len(points),bool)),('dent',selected),
                           ('fitting_visible_dent',selected&visible)):
        grids[name]=np.histogram2d(lon[selection],lat[selection],bins=bins)[0].astype(int).tolist()
    return dict(reference_median_radius=radius,inward_threshold=threshold,extent=extent,
                radial_deviation=stats(inward),lower_hemisphere_dent_count=int((selected&(z<0)).sum()),
                lower_fitting_visible_dent_count=int((selected&visible&(z<0)).sum()),
                longitude_edges=bins[0].tolist(),latitude_edges=bins[1].tolist(),bin_counts=grids)
