"""Read Gate 32 files and score coarse geometry against frozen Gate 31 support."""
from pathlib import Path

import numpy as np

from audits.bell_calibration_e11 import rays
from benchmarks.bear_gate31 import area_samples, surface_scores
from benchmarks.bell_geometry_gate102 import areas, domain_cells, face_domain, numerical_cleanup, topology
from benchmarks.bell_nero_gate29 import check, item, read, write
from experiments.analyze_bear_gate31 import distance, metric_scene, signed_visible_normals, silhouette, summary, visible
from experiments.bear_gate31_adapters import APPEARANCE_SIZE, SIZE
from experiments.bear_initialization_gate32_train import CELLS, GRID, PANEL_RAYS, PROBES, SNAPSHOTS, STEPS
from infrastructure.signatures import require

REGIONS = ('whole', 'tray_floor', 'tray_inner_walls', 'tray_rim', 'bear_body', 'ambiguous_or_other')


def region_masks(position, normal, hit):
    """Conservative disjoint scan-coordinate cohorts selected before any new fit."""
    x, y, z = position.T
    nz = normal[:, 2]
    tray = hit & (x >= .015) & (x <= .42) & (y >= -.25) & (y <= .44) & (z >= -.09) & (z <= .09)
    floor = tray & (x <= .29) & (y >= -.15) & (y <= .34) & (z <= .02) & (nz >= .85)
    walls = tray & (z >= .005) & (z < .048) & (abs(nz) < .8)
    rim = tray & (z >= .045) & (nz >= .55) & ~walls
    body = hit & ~tray & ((z > .10) | ((x < -.07) & (z > -.10)))
    return dict(zip(REGIONS, (hit, floor, walls, rim, body, hit & ~(floor|walls|rim|body))))


def capture_references(plan):
    f = plan['bear']
    c = plan['scan_witnesses']
    root = Path(c['root'])
    h,w = APPEARANCE_SIZE
    camera_file = check(Path(f['held_calibration']),f['held_calibration_identity'])
    with np.load(camera_file,allow_pickle=False) as z:
        require(list(zip(z['filenames'].tolist(), z['camera_ids'].tolist())) ==
                [tuple(row) for row in f['split']['held_view_nvs']], 'Detached held calibration')
        cameras = [(int(i),p,k) for i,p,k in zip(z['camera_ids'],z['pose'],z['K'])]
    result={}
    for camera,pose,k in cameras:
        o,d = rays(pose, np.diag([w/SIZE[1],h/SIZE[0],1.])@k,h,w)
        name=f'geometry-camera-{camera}.npz'
        with np.load(check(root/name,c['files'][name]),allow_pickle=False) as z:
            depth=z['reference_depth'].ravel()
            normals=z['reference_normal'].reshape(-1,3)
        valid=np.isfinite(depth)
        positions=o+d*np.where(valid,depth,0)[:,None]
        tape=np.ascontiguousarray(np.concatenate((o,d),axis=1),np.float32)
        result[str(camera)]=(tape,depth,normals,region_masks(positions,normals,valid))
    return result


def coarse_surface(raw, voxel, faces):
    require(raw.dtype==np.float32 and raw.shape==(GRID,)*3 and np.isfinite(raw).all(), 'Malformed 64-cubed grid')
    axes=[np.linspace(-1,1,GRID,dtype=np.float32)]*3
    nodes=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1)
    radius=np.linalg.norm(nodes,axis=-1)
    outside=radius>=1
    supported,partial=domain_cells(outside)
    cell_values=[raw[i:i+GRID-1,j:j+GRID-1,k:k+GRID-1] for i in (0,1) for j in (0,1) for k in (0,1)]
    # Fraction of supported cell centers that linearly interpolate negative.
    negative=np.sum(cell_values,axis=0)<0
    volumes=dict(inside_negative_nodes=int(((raw<0)&~outside).sum()),
                 outside_negative_nodes=int(((raw<0)&outside).sum()),
                 negative_cell_volume=float((negative&supported).sum()*(2/(GRID-1))**3),
                 supported_volume=float(supported.sum()*(2/(GRID-1))**3))
    fixed={}
    for name,selected,value in (('inner',radius<.1,raw-(radius-.1)),
                                ('outer',(radius>1.05)&(radius<1.2),(radius-1.05)-raw)):
        hinge=np.maximum(value[selected],0.)
        fixed[name]=dict(candidates=int(selected.sum()),positive=int((hinge>0).sum()),
                         above_threshold=int((hinge>1e-5).sum()),violation=summary(hinge))
    volumes['fixed_grid_stability_witness']=fixed
    if raw.min()>=0 or raw.max()<0:
        require(len(faces)==0, 'Unexpected surface without a zero crossing')
        return None,dict(volumes,status='no_zero_crossing',retained_faces=0)
    require(voxel.ndim==faces.ndim==2 and voxel.shape[1]==faces.shape[1]==3
            and np.isfinite(voxel).all() and (voxel>=0).all() and (voxel<=GRID-1).all()
            and faces.dtype.kind in 'iu' and (faces>=0).all() and (faces<len(voxel)).all(),
            'Malformed native marching-cubes output')
    if len(faces)==0:
        return None,dict(volumes,status='no_marching_faces',retained_faces=0)
    require(len(faces)<=5*(GRID-1)**3,'Exceeded marching cube face bound')
    keep,*_=face_domain(voxel,faces,supported,partial)
    world=voxel/(GRID-1)*2-1
    if not keep.any() or not (areas(world.astype(np.float32),faces[keep])>0).any():
        return None,dict(volumes,status='no_positive_fully_supported_faces',raw_faces=len(faces),retained_faces=0)
    v,f,_,_,_,clean=numerical_cleanup(world,faces,keep)
    connected,_,_=topology(v,f)
    return (v,f),dict(volumes,status='present',raw_faces=len(faces),retained_faces=len(f),
                      topology=connected,cleanup=clean)


def mesh_scene(mesh):
    import open3d as o3
    v,f=mesh
    scene=o3.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3.core.Tensor(v,dtype=o3.core.Dtype.Float32),
                        o3.core.Tensor(f,dtype=o3.core.Dtype.UInt32))
    return scene


def metrics(pred, pn, ray, ref, sn, regions, samples=None):
    hit=np.isfinite(pred)
    ref_hit=regions['whole']
    result={}
    for name, mask in regions.items():
        use=hit&mask
        if name=='whole':
            row=silhouette(ref_hit,hit)
        else:
            row=dict(reference=int(mask.sum()),common=int(use.sum()),missing=int((mask&~hit).sum()))
        _,_,angles,excluded=signed_visible_normals(sn,pn,ray[:,3:],mask,use)
        signed=ref[use]-pred[use]
        if samples is not None:
            samples[name].append((signed,angles))
        row.update(signed_depth=summary(signed),absolute_depth=summary(abs(signed)),signed_normal_degrees=summary(angles),
                   reference_backfacing_excluded=excluded,severe_displacement_above_02=int((abs(signed)>.02).sum()),
                   severe_normals_above_45=int((angles>45).sum()))
        result[name]=row
    return result


def factorial(values):
    """Each contrast is an ordered difference of single-seed cell outcomes."""
    if any(x is None for x in values.values()):
        return dict(cells=values, status='undefined_in_one_or_more_cells')
    ref=values['m03-s3']
    stability={m:values[f'm{m}-s3']-values[f'm{m}-s1'] for m in ('01','03','10')}
    return dict(cells=values, anchored_to_m03_s3={k:v-ref for k,v in values.items()},
                stability_3_minus_1=stability,
                mask_minus_03_same_stability={str(s):{m:values[f'm{m}-s{s}']-values[f'm03-s{s}']
                                                       for m in ('01','10')} for s in (3,1)},
                interaction_vs_m03={m:stability[m]-stability['03'] for m in ('01','10')})


def verify(plan, args, batch):
    from experiments.bear_initialization_gate32 import identities

    phase_rows={}
    records={}
    summary_files={}
    references=capture_references(plan)
    f=plan['bear']
    scan,v,faces=metric_scene(check(Path(f['reference_path']), f['reference']))
    scan_points=area_samples(v,faces,plan['offline']['surface_samples_per_mesh'])
    for arm in CELLS:
        root=batch/arm
        receipt=read(root/'receipt.json')
        require(all(receipt[k]==v for k,v in identities(plan,args,arm).items()) and receipt['status']=='complete'
                and receipt['phase']=='geometry_train' and receipt['factors']==plan['factor_levels'][arm]
                and receipt['work']==plan['native_work_per_arm']
                and receipt['cleanup_verified'] and receipt['adam_returns']==STEPS
                and (batch/f'{arm}-exit-code.txt').read_text().strip()=='0'
                and (batch/f'{arm}-container-absent.txt').read_text().strip()=='absent'
                and receipt['checkpoint_loads']==1 and receipt['initial_state_sha256']==plan['initial_state_sha256']
                and receipt['step_1000_gate']['passed'] and receipt['ray_pool_size']==len(f['split']['train'])*SIZE[0]*SIZE[1],
                'Incomplete or detached Bear history')
        require(tuple(sorted(int(x) for x in receipt['snapshots']))==SNAPSHOTS and
                tuple(row['step'] for row in receipt['probes'])==PROBES,
                'Incomplete Bear diagnostic schedule')
        work=receipt['study_work']
        require(set(work)==set(plan['study_work_per_arm']) and
                all(work[k]==v for k,v in plan['study_work_per_arm'].items() if k!='diagnostic_reverse_sweeps')
                and work['diagnostic_reverse_sweeps']==sum(z['additional_reverse_sweeps'] for z in receipt['probes'])
                and all(0<=z['additional_reverse_sweeps']<=8 for z in receipt['probes'])
                and 0<=work['diagnostic_reverse_sweeps']<=64,'Unexpected Bear diagnostic work')
        history=read(root/'continuation-state.json')
        require(history['completed']==STEPS and history['train_ray_cursor']==512*STEPS
                and history['dummy_loader_yielded']==STEPS and
                history['bound_endpoint']==receipt['endpoint_checkpoint'], 'Detached continuation state')
        check(root/'checkpoints/model.pth',receipt['endpoint_checkpoint'])
        with np.load(root/'continuation-rng.npz',allow_pickle=False) as z:
            require(set(z.files)=={'cpu','cuda','numpy','shuffle_cpu','before_loader_cpu'}
                    and all(z[k].ndim==1 and z[k].size>0 for k in z.files),'Incomplete RNG state')
        phase_rows[arm]=receipt
        snapshots={}
        for step in SNAPSHOTS:
            file=check(root/f'snapshot-{step:04d}.npz',receipt['snapshots'][str(step)]['identity'])
            with np.load(file,allow_pickle=False) as z:
                use=z['target_mask'].astype(bool)
                require(use.shape==(PANEL_RAYS,) and int(use.sum())==PANEL_RAYS//2,'Detached opacity panel')
                mesh,row=coarse_surface(z['raw_SDF'],z['voxel_vertices'],z['voxel_faces'])
                row['opacity']={k:{'foreground':summary(z[k][use]),'background':summary(z[k][~use])}
                                for k in ('fg_acc','acc')}
            candidate=mesh_scene(mesh) if mesh is not None else None
            if candidate is not None:
                points=area_samples(*mesh,plan['offline']['surface_samples_per_mesh'])
                row['surface']=surface_scores(distance(scan,points),distance(candidate,scan_points))
            else:
                row['surface']=None
            row['cameras']={}
            samples={part:[] for part in REGIONS}
            for camera,(tape,depth,normals,region) in references.items():
                if candidate is None:
                    predicted=np.full(depth.shape,np.inf,np.float32)
                    pred_normals=np.zeros_like(normals)
                else:
                    predicted,pred_normals=visible(candidate,tape)
                row['cameras'][camera]=metrics(predicted,pred_normals,tape,depth,normals,region,samples)
            counts={key:sum(c['whole'][key] for c in row['cameras'].values())
                    for key in ('common','reference','reconstructed','missing','excess')}
            row['held_pooled_support']=dict(counts, IoU=counts['common']/
                (counts['common']+counts['missing']+counts['excess']))
            row['pooled_regions']={}
            for part in REGIONS:
                signed,angles=[np.concatenate(v) for v in zip(*samples[part])]
                detections={k:sum(c[part][k] for c in row['cameras'].values())
                            for k in ('reference','common','missing','reference_backfacing_excluded')}
                row['pooled_regions'][part]=dict(detections,absolute_depth=summary(abs(signed)),signed_depth=summary(signed),
                    signed_normal_degrees=summary(angles),severe_normals_above_45=int((angles>45).sum()),
                    severe_displacement_above_02=int((abs(signed)>.02).sum()))
            snapshots[str(step)]=row
        records[arm]=dict(snapshots=snapshots,probes=receipt['probes'],work=work)
        names=['receipt.json','continuation-state.json','continuation-rng.npz','checkpoints/model.pth',
               *(f'snapshot-{s:04d}.npz' for s in SNAPSHOTS)]
        summary_files.update({f'{arm}/{name}':item(root/name) for name in names})
    for field in ('initial_state_sha256','fixed_ray_panel_sha256','training_prefix_sha256','shared_sdf_parameter_names'):
        require(all(r[field]==phase_rows['m03-s3'][field] for r in phase_rows.values()),'Unmatched factor input '+field)
    def initial_snapshot(root):
        with np.load(root/'snapshot-0000.npz',allow_pickle=False) as z:
            return tuple(z[k].tobytes() for k in ('raw_SDF','target_mask','fg_acc','acc'))
    anchor=initial_snapshot(batch/'m03-s3')
    require(all(initial_snapshot(batch/arm)==anchor for arm in CELLS),'Initial SDF or fitting opacity mismatch')
    contrasts={}
    for step in SNAPSHOTS:
        rows={k:v['snapshots'][str(step)] for k,v in records.items()}
        contrasts[str(step)] = {
            'IoU':factorial({k:v['held_pooled_support']['IoU'] for k,v in rows.items()}),
            'negative_volume':factorial({k:v['negative_cell_volume'] for k,v in rows.items()}),
            'missing':factorial({k:v['held_pooled_support']['missing'] for k,v in rows.items()}),
            'excess':factorial({k:v['held_pooled_support']['excess'] for k,v in rows.items()}),
            **{part+'_missing':factorial({k:v['pooled_regions'][part]['missing'] for k,v in rows.items()})
                for part in REGIONS[1:]}}
        for part in REGIONS:
            for quantity in ('absolute_depth','signed_normal_degrees'):
                for name, index in (('median',0),('p95',2)):
                    values={k:(v['pooled_regions'][part][quantity]['quantiles'] or [None]*4)[index] for k,v in rows.items()}
                    contrasts[str(step)][f'{part}_{quantity}_{name}']=factorial(values)
    actual_rays=len(CELLS)*len(SNAPSHOTS)*sum(len(t[1]) for t in references.values())
    actual_distances=2*plan['offline']['surface_samples_per_mesh']*sum(
        row['surface'] is not None for record in records.values() for row in record['snapshots'].values())
    require(actual_rays<=plan['offline']['raster_ray_positions_max']
            and actual_distances<=plan['offline']['distance_queries_max'],'Offline assessment work cap')
    out=batch/'analysis.json'
    write(out,dict(records=records,factorial=contrasts,
                   offline_work=dict(raster_ray_positions=actual_rays,distance_queries=actual_distances),
                   scope='single seed, Bear development views, coarse 64-cubed early geometry'))
    plot=batch/'initialization-trajectories.pdf'
    figure(plot,records)
    write(batch/'verification.json',dict(identities(plan,args,'verify'),status='complete',analysis=item(out),
                                        trajectories=item(plot),verified=summary_files))


def figure(path,records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(2,2,figsize=(8.8,6),layout='constrained')
    palette={'m01':'#0072b2','m03':'#009e73','m10':'#d55e00'}
    for arm,record in records.items():
        mask,stability=arm.split('-')
        style=dict(color=palette[mask],linestyle='-' if stability=='s3' else '--',marker='o',ms=2.5)
        snapshots=[record['snapshots'][str(s)] for s in SNAPSHOTS]
        axes[0,0].plot(SNAPSHOTS,[s['held_pooled_support']['IoU'] for s in snapshots],label=arm,**style)
        axes[0,1].plot(SNAPSHOTS,[s['pooled_regions']['tray_floor']['missing'] for s in snapshots],**style)
        for ax,group in ((axes[1,0],('foreground','background')),(axes[1,1],('inner','outer'))):
            values=[sum(z['terms'][k]['weighted_gradient_norm'] for k in group) for z in record['probes']]
            ax.plot(PROBES,values,**style)
            ax.set_yscale('symlog',linthresh=1e-8)
    for ax,title in zip(axes.flat,('Held silhouette IoU','Missing scan tray-floor rays',
                                    'Mask gradient norms, sum of parts','Stability gradient norms, sum of parts')):
        ax.set_title(title)
        ax.set_xlabel('Completed updates' if ax in axes[0] else 'Iteration before update')
    axes[0,0].legend(ncol=2,fontsize=8,frameon=False)
    fig.savefig(path)
    plt.close(fig)
