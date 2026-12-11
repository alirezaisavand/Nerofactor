"""Fixed-frame endpoint scoring. All measurements run after native workers exit."""
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from audits.bell_calibration_e11 import rays
from benchmarks.bear_gate31 import area_samples, surface_scores
from benchmarks.bell_nero_gate29 import check, item, read, write
from experiments.analyze_bear_gate31 import distance, metric_scene, silhouette, summary, visible
from experiments.analyze_bear_initialization_gate32 import REGIONS, region_masks
from experiments.bear_full_endpoint_gate34 import SCAN_CAMERAS, context_inputs, prefix_inputs
from experiments.bear_full_endpoint_gate34_train import ARMS, compare_prefix
from experiments.bear_gate31 import identity
from experiments.bear_gate31_adapters import APPEARANCE_SIZE, G_KEEP, SIZE
from infrastructure.signatures import require
from infrastructure.stage_sources import ROOT

METHODS=(*ARMS,'gate31')


def checked_arm(f,args,batch,arm):
    results=[]
    for suffix,phase in (('train','geometry_train'),('extract','geometry_extract')):
        label=f'{arm}-{suffix}'
        root=batch/label
        r=read(root/'receipt.json')
        require(r['study_arm']==arm and r['status']=='complete' and r['cleanup_verified']
                and all(r[k]==v for k,v in identity(f,args,phase).items())
                and r['mask_policy']==f['mask_policy']
                and (batch/f'{label}-exit-code.txt').read_text().strip()=='0'
                and (batch/f'{label}-container-absent.txt').read_text().strip()=='absent',
                'Incomplete Bear endpoint phase: '+label)
        results.append((root,r))
    (train,g),(extract,x)=results
    require(g['adam_returns']==g['mask_forward_calls']==300000
            and g['validation_calls']==g['periodic_saves']==300 and g['work']==f['work']['geometry_train']
            and g['checkpoint_loads']==x['checkpoint_loads']==1
            and g['prefix_work']==f['prefix_work'] and g['stability_rows']==1000
            and g['paired_v2_reverse_sweeps']==0 and g['prefix_gate']['passed']
            and g['prefix_gate']==read(train/'prefix-regression.json')
            and x['SDF_gate']['passed'] and x['work']['SDF_grid_points']==512**3 and x['work']['extractions']==1
            and all(0<=v<=f['work']['geometry_extract'][k] for k,v in x['work'].items()),
            'Incomplete full history, prefix or extraction: '+arm)
    for step in G_KEEP:
        check(train/f'checkpoints/model-step{step}.pth',g['retained_checkpoints'][str(step)])
    require(g['retained_checkpoints']['300000']==g['endpoint_checkpoint']==x['material_handoff']['checkpoint'],
            'Detached extracted endpoint weights')
    check(train/'checkpoints/model.pth',g['endpoint_checkpoint'])
    for step,row in g['snapshots'].items():
        check(train/f'snapshot-{int(step):04d}.npz',row['identity'])
    check(train/'stability-activation.jsonl',g['stability_ledger'])
    # Replay the same 1k admission with only the archived portion of the longer receipt.
    archive=prefix_inputs(f,arm)
    short=dict(g,training_witnesses=[r for r in g['training_witnesses'] if r['completed']<=1000])
    require(compare_prefix(short,read(archive/'receipt.json'),train,archive)==g['prefix_gate']['max_abs'],
            'Offline prefix replay differs')
    with np.load(extract/'SDF-witnesses.npz',allow_pickle=False) as z:
        s=x['SDF_gate']
        require(len(z['points'])==s['samples']==x['work']['SDF_gradient_points']
                and 3*len(z['points'])==x['work']['SDF_witness_points']
                and int(z['eligible'].sum())==s['eligible']
                and int((z['eligible'] & ~z['consistent']).sum())==s['interior_failures']
                and int(z['signed_failed'].sum())==s['signed_orientation_failures'],
                'Detached saved SDF witness counts')
    path=check(extract/'candidate.ply',x['geometry']['mesh'])
    require(item(path)==x['material_handoff']['mesh'],'Detached endpoint mesh')
    return train,g,x,path


def winding_error(reference, prediction):
    return np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i', reference, prediction),-1,1)))


def regional_scores(depth, scan_depth, normals, scan_normal, direction, supports):
    """Groups hold the measured errors and their explicit eligible denominators."""
    front=np.einsum('ij,ij->i',scan_normal,-direction)>0
    return {name:(int(mask.sum()),scan_depth[mask]-depth[mask],
                  winding_error(scan_normal[mask&front],normals[mask&front]))
            for name,mask in supports.items()}


def pool_regions(cases, reference_count):
    hits=sum(c[0] for c in cases)
    dep, ang=(np.concatenate([c[i] for c in cases]) for i in (1,2))
    return dict(reference=reference_count, common=hits, missing=reference_count-hits,
                coverage=hits/max(reference_count,1), normal_eligible=len(ang), reference_backface_excluded=hits-len(ang),
                signed_depth_scan_minus_candidate=summary(dep), absolute_depth=summary(abs(dep)),
                signed_normal_degrees=summary(ang), depth_gt_02=int((abs(dep)>.02).sum()),
                normal_gt_45=int((ang>45).sum()))


def held_scores(f,scenes,context,out):
    h,w=APPEARANCE_SIZE
    calibration=check(Path(f['held_calibration']),f['held_calibration_identity'])
    with np.load(calibration,allow_pickle=False) as z:
        ids=list(zip(z['filenames'].tolist(),z['camera_ids'].tolist()))
        require(ids==[tuple(row) for row in f['split']['held_view_nvs']]
                and tuple(i for _,i in ids)==SCAN_CAMERAS,'Detached held calibration')
        cameras=list(zip((i for _,i in ids),z['pose'],z['K']))
    per_camera={}
    counts=dict.fromkeys(REGIONS,0)
    pooled={method:defaultdict(lambda:defaultdict(list)) for method in METHODS}
    used_rays=0
    for camera,pose,k in cameras:
        o,d=rays(pose,np.diag([w/SIZE[1],h/SIZE[0],1.])@k,h,w)
        ray=np.concatenate((o,d),axis=1)
        with np.load(context/f'geometry-camera-{camera}.npz',allow_pickle=False) as z:
            sd=z['reference_depth'].ravel()
            sn=z['reference_normal'].reshape(-1,3)
            predictions={'gate31':(z['reconstructed_depth'].ravel(),z['reconstructed_normal'].reshape(-1,3))}
        for arm in ARMS:
            depth,inward=visible(scenes[arm],ray)
            predictions[arm]=(depth,-inward)
            used_rays+=len(depth)
        scan_hit=np.isfinite(sd)
        positions=o+d*np.where(scan_hit,sd,0.)[:,None]
        region=region_masks(positions,sn,scan_hit)
        for key in REGIONS:
            counts[key]+=int(region[key].sum())
        hit={k:np.isfinite(v[0]) for k,v in predictions.items()}
        common=scan_hit & hit['original'] & hit['continuous'] & hit['gate31']
        paired=scan_hit & hit['original'] & hit['continuous']
        per_camera[str(camera)]={}
        for method,(depth,normal) in predictions.items():
            own=hit[method]
            per_camera[str(camera)][method]=dict(support=silhouette(scan_hit,own))
            scopes={'own':own,'all_methods':common}
            if method in ARMS:
                scopes['A_B_common']=paired
            for scope,mask in scopes.items():
                group=regional_scores(depth,sd,normal,sn,d,{k:mask & v for k,v in region.items()})
                per_camera[str(camera)][method][scope]={k:pool_regions([r],int(region[k].sum())) for k,r in group.items()}
                for k,r in group.items():
                    pooled[method][scope][k].append(r)
        if camera in (5,35,65):
            np.savez_compressed(out/f'held-{camera}.npz',scan_depth=sd.reshape(h,w),scan_normal=sn.reshape(h,w,3),
                three_way=common.reshape(h,w),**{f'{k}_depth':v[0].reshape(h,w) for k,v in predictions.items()},
                **{f'{k}_normal':v[1].reshape(h,w,3) for k,v in predictions.items()})
    require(used_rays==f['offline']['held_primary_rays'],'Unexpected held closest-hit work')
    totals={}
    for method,scopes in pooled.items():
        cams=[v[method]['support'] for v in per_camera.values()]
        p={k:sum(r[k] for r in cams) for k in ('raster','reference','reconstructed','common','missing','excess')}
        p.update(IoU=p['common']/max(p['common']+p['missing']+p['excess'],1),
                 recall=p['common']/max(p['reference'],1),precision=p['common']/max(p['reconstructed'],1))
        totals[method]=dict(support=p,**{scope:{k:pool_regions(v,counts[k]) for k,v in values.items()}
                                       for scope,values in scopes.items()})
    return dict(by_camera=per_camera,pooled=totals),used_rays


def plane_relief(height,mask,radius):
    """Center minus symmetric axial mean at the fixed physical stencil radius."""
    z=np.where(mask,height,0.)
    r=radius
    taps=((z[r:-r,r:-r],mask[r:-r,r:-r]),(z[:-2*r,r:-r],mask[:-2*r,r:-r]),
          (z[2*r:,r:-r],mask[2*r:,r:-r]),(z[r:-r,:-2*r],mask[r:-r,:-2*r]),
          (z[r:-r,2*r:],mask[r:-r,2*r:]))
    valid=np.logical_and.reduce([m for _,m in taps])
    value=taps[0][0]-sum(a for a,_ in taps[1:])/4
    return value,valid


def tray_scores(f,scenes,out):
    p=f['regional']
    x,y=np.meshgrid(np.asarray(p['x_mm'],float)*.001,np.asarray(p['y_mm'],float)*.001,indexing='xy')
    z=np.full_like(x,p['origin_z'])
    tape=np.stack((x,y,z,np.zeros_like(z),np.zeros_like(z),-np.ones_like(z)),axis=-1).reshape(-1,6)
    scans={}
    for method,scene in scenes.items():
        depth,n=visible(scene,tape)
        scans[method]=(p['origin_z']-depth,n if method=='scan' else -n)
    sh,sn=scans['scan']
    scan_hit=np.isfinite(sh)
    points=np.column_stack((x.ravel(),y.ravel(),np.where(scan_hit,sh,0.)))
    region=region_masks(points,sn,scan_hit)
    floor=region['tray_floor'] & (sn[:,2]>0)
    rim=region['tray_rim'] & (sn[:,2]>0)
    wall=region['tray_inner_walls']
    front={method:np.isfinite(height) & (normal[:,2]>0) for method,(height,normal) in scans.items()}
    # Wall profiles include valid first intersections even when a panel is backfacing.
    common=np.logical_and.reduce([np.isfinite(scans[k][0]) for k in METHODS])
    paired=np.isfinite(scans['original'][0]) & np.isfinite(scans['continuous'][0])
    shape=x.shape
    scan_relief,eligible=plane_relief(sh.reshape(shape),floor.reshape(shape),p['relief_radius_cells'])
    result={}
    for method in METHODS:
        height,normal=scans[method]
        result[method]={}
        for label,support in (('own',np.isfinite(height)),('all_methods',common),('A_B_common',paired)):
            if label=='A_B_common' and method=='gate31':
                continue
            metrics={}
            medians={}
            for key,roi in (('floor',floor),('rim',rim),('wall',wall)):
                hit=roi & support
                require((~hit|np.isfinite(height)).all(),'Invalid tray profile support')
                details=dict(reference=int(roi.sum()), common=int(hit.sum()), missing=int((roi&~hit).sum()),
                             candidate_backfacing=int((hit&~front[method]).sum()),
                             scan_minus_height=summary(sh[hit]-height[hit]), absolute_height=summary(abs(sh[hit]-height[hit])))
                if key=='wall':
                    a,b=(np.degrees(np.arccos(np.clip(abs(v[hit,2]),0,1))) for v in (sn,normal))
                    details.update(signed_inclination_scan_minus_candidate=summary(a-b),
                                   absolute_inclination=summary(abs(a-b)),
                                   signed_normal_degrees=summary(winding_error(sn[hit],normal[hit])))
                metrics[key]=details
                medians[key]=(float(np.median(sh[hit])),float(np.median(height[hit]))) if hit.any() else None
            if medians['floor'] is not None and medians['rim'] is not None:
                sr,cr=np.subtract(medians['rim'],medians['floor'])
                metrics['recess']=dict(scan=float(sr),candidate=float(cr),scan_minus_candidate=float(sr-cr))
            else:
                metrics['recess']=None
            values,valid=plane_relief(height.reshape(shape),(floor&support).reshape(shape),p['relief_radius_cells'])
            require((~valid|eligible).all(),'Floor stencil escaped scan inventory')
            metrics['floor_detail']=dict(reference=int(eligible.sum()), retained=int(valid.sum()),
                signed_relief_scan_minus_candidate=summary(scan_relief[valid]-values[valid]),
                absolute_relief_error=summary(abs(scan_relief[valid]-values[valid])),
                scan_abs_relief=summary(abs(scan_relief[valid])),candidate_abs_relief=summary(abs(values[valid])))
            result[method][label]=metrics
    np.savez_compressed(out/'tray-profiles.npz',x=x,y=y,floor=floor.reshape(shape),rim=rim.reshape(shape),
        wall=wall.reshape(shape),**{f'{k}_height':v[0].reshape(shape) for k,v in scans.items()},
        **{f'{k}_front':front[k].reshape(shape) for k in scans},
        **{f'{k}_normal':v[1].reshape(*shape,3) for k,v in scans.items()})
    work=len(scans)*len(tape)
    require(work==f['offline']['tray_profile_rays'],'Unexpected tray-profile ray count')
    return result,work


def primary_contrast(tray):
    measures={}
    for method in ARMS:
        row=tray[method]['all_methods']
        measures[method]=dict(
            absolute_recess_bias=abs(row['recess']['scan_minus_candidate']) if row['recess'] else None,
            floor_relief_p95=(row['floor_detail']['absolute_relief_error']['quantiles'] or [None]*4)[2],
            inner_wall_height_p95=(row['wall']['absolute_height']['quantiles'] or [None]*4)[2])
    a,b=(measures[k] for k in ARMS)
    deltas={k:(b[k]-x if x is not None and b[k] is not None else None) for k,x in a.items()}
    return dict(common_support='finite first hits in scan and all three meshes',per_arm=measures,
                continuous_minus_original=deltas,
                missing_on_own_support={m:{k:tray[m]['own'][k]['missing'] for k in ('floor','wall','rim')}
                                        for m in ARMS})


def validation_rows(path):
    rows=[]
    for i,line in enumerate(path.read_text().splitlines(),1):
        parts=line.split()
        require(parts[0]=='val','Detached native validation row')
        rows.append(dict(step=1000*i,**{k.rsplit('-',1)[-1]:float(v) for k,v in zip(parts[1::2],parts[2::2])}))
    require(len(rows)==300,'Incomplete validation trajectory')
    return rows


def figures(out,regional,validation):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    with np.load(out/'tray-profiles.npz',allow_pickle=False) as z:
        x,y=z['x'],z['y']
        palette=dict(scan='#333333',original='#0072b2',continuous='#d55e00',gate31='#009e73')
        for axis,lines in (('x',regional['x_sections_mm']),('y',regional['y_sections_mm'])):
            fig,axs=plt.subplots(2,3,figsize=(10,6),sharex=True,sharey=True,layout='constrained')
            for ax,value in zip(axs.flat,lines):
                i=(regional[f'{axis}_mm']).index(value)
                select=(slice(None),i) if axis=='x' else (i,slice(None))
                horizontal=(y if axis=='x' else x)[select]
                roi=(z['floor']|z['wall']|z['rim'])[select]
                for method in palette:
                    h=z[f'{method}_height'][select]
                    ax.plot(horizontal,np.where(np.isfinite(h)&roi,h,np.nan),label=method,color=palette[method],lw=1.25)
                ax.set_title(f'{axis} = {value/1000:.3f}')
                ax.grid(alpha=.2)
            for ax in list(axs.flat)[len(lines):]:
                ax.set_axis_off()
            fig.supxlabel('Scan y' if axis=='x' else 'Scan x')
            fig.supylabel('Elevation in normalized scan coordinates')
            fig.legend(*axs.flat[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
            fig.savefig(out/f'tray-{axis}-sections.pdf')
            plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(8,3.2),layout='constrained')
    for method,rows in validation.items():
        for ax,key in zip(axs,('psnr','ssim')):
            ax.plot([r['step'] for r in rows],[r[key] for r in rows],label=method,color=palette[method],lw=1.)
            ax.set_xlabel('Completed updates')
            ax.set_ylabel(f'Camera 49 {key.upper()}')
    axs[0].legend(frameon=False)
    fig.savefig(out/'validation-trajectories.pdf')
    plt.close(fig)


def verify(f,args,batch):
    require((batch/'image-id.txt').read_text().strip()==f['image'],'Detached Gate 34 runtime')
    context=context_inputs(f)
    archive=f['context']
    g31=read(ROOT/archive['training']['path'])
    x31=read(ROOT/archive['extraction']['path'])
    proof={}
    validation={}
    out=batch/'comparison'
    out.mkdir()
    scenes={}
    samples={}
    scan,v,t=metric_scene(check(Path(f['reference_path']),f['reference']))
    n=f['offline']['surface_samples_per_mesh']
    scan_points=area_samples(v,t,n)
    surfaces={}
    topology={'gate31':x31['geometry']['topology_after']}
    for arm in ARMS:
        train,g,x,path=checked_arm(f,args,batch,arm)
        proof[arm]={'prefix_regression':g['prefix_gate'],'native_train':item(train/'receipt.json'),
                    'native_extract':item(batch/f'{arm}-extract/receipt.json'),'mesh':item(path),
                    'training_work':g['work'],'extraction_work':x['work'],
                    'training_seconds':g['wall_seconds'],'extraction_seconds':x['wall_seconds'],
                    'fitting_support':x['material_handoff'],'fitting_support_by_camera':x['inventory'],
                    'mask_trajectory':item(train/'mask-components.jsonl')}
        scene,vertices,faces=metric_scene(path)
        scenes[arm]=scene
        a,b=distance(scan,area_samples(vertices,faces,n)),distance(scene,scan_points)
        require(len(a)==len(b)==n,'Unexpected bidirectional distance count')
        surfaces[arm]=surface_scores(a,b)
        samples[f'{arm}_to_scan']=a
        samples[f'scan_to_{arm}']=b
        validation[arm]=validation_rows(train/'logs/val.txt')
        require(abs(validation[arm][-1]['psnr']-g['last_validation']['native_PSNR'])<=5e-6,'Detached final validation')
        topology[arm]=x['geometry']['topology_after']
        if arm=='original':
            keys=('initial_state_sha256','effective_renderer','effective_trainer','effective_shader',
                  'scheduler','optimizer_defaults','runtime','mask_policy','ray_pool_size')
            matched={}
            for key in keys:
                actual=g[key]
                if key in ('effective_renderer','effective_trainer') and 'SDF_loss_weight' not in g31[key]:
                    actual={k:v for k,v in actual.items() if k!='SDF_loss_weight'}
                matched[key]=actual==g31[key]
            proof['gate31_initial_mask_contrast']=dict(visible_settings_match=matched,
                admitted_settings_match=all(matched.values()),archive_has_exact_ray_prefix_hash='training_prefix_sha256' in g31,
                interpretation='early mask contrast conditional on matched settings and deterministic source-bound replay')
    np.savez_compressed(out/'surface-distances.npz',**samples)
    with np.load(context/'surface-distances.npz',allow_pickle=False) as z:
        surfaces['gate31']=surface_scores(z['reconstructed_to_scan'],z['scan_to_reconstructed'])
    with (ROOT/archive['validation']['path']).open() as s:
        validation['gate31']=[{k:int(v) if k=='step' else float(v) for k,v in r.items()} for r in csv.DictReader(s)]
    held,held_work=held_scores(f,scenes,context,out)
    gate31,_,_=metric_scene(check(Path(archive['mesh_path']),x31['geometry']['mesh']))
    tray,tray_work=tray_scores(f,dict(scenes,gate31=gate31,scan=scan),out)
    figures(out,f['regional'],validation)
    write(out/'analysis.json',dict(arms=proof,held=held,bidirectional_surface=surfaces,topology=topology,tray=tray,
                                  primary_tray_contrast=primary_contrast(tray),
                                  validation=validation,
                                  work=dict(held_primary_rays=held_work,tray_profile_rays=tray_work,distance_queries=4*n)))
    require(4*n==f['offline']['distance_queries'],'Unexpected surface-distance work')
    write(batch/'verification.json',dict(identity(f,args,'verify'),status='complete',
          archived_geometry=f['context'],results={p.name:item(p) for p in sorted(out.iterdir())}))
