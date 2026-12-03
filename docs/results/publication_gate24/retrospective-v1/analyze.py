"""CPU-only analysis of saved Bell geometry outputs and native validation JPEGs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, map_coordinates

from audits.bell_calibration_e11 import rays
from benchmarks import bell_geometry_gate24 as b
from benchmarks.bell_geometry_e11 import intersect, mesh_arrays
from experiments.evaluate_bell_tensor_appearance_gate24 import numeric, distribution
from experiments.report_bell_geometry_gate25 import logged_metric

FREEZE = 'efcf52056c850b94f7f38578c41a134fc0f00893315d949bcb6f60885be14189'
STEPS = (15000, 30000, 50000, 300000)
LABELS = ('Gate 22', 'Gate 24')
VIS = 'workspace/data/train_vis/bell_shape-val'
SIZE = 32
THRESHOLDS = (64, 96, 128)
PRIMARY = 96


def catalogue(root, receipt):
    ids = range(1000,300001,1000)
    result = {}
    for step in ids:
        name = f'{VIS}/{step-1}-index-0.jpg'
        path = b.check(root/'train'/name,receipt['artifacts'][name])
        result[step] = path
    return result


def montage(path):
    a=np.asarray(Image.open(path).convert('RGB'))
    n=a.shape[0]//5
    b.require(a.shape==(5*n,4*n,3),'Unexpected native JPEG layout')
    return dict(target=a[:n,:n],rgb=a[:n,n:2*n],normal=a[:n,2*n:3*n],
                last_left=a[4*n:5*n,:n], last_right=a[4*n:5*n,2*n:3*n])


def exact_center_rays(vertices, faces, pose, k):
    """Cull triangles in the calibrated image plane before the existing FP64 test."""
    w=SIZE
    camera=vertices.astype(float)@pose[:,:3].astype(float).T+pose[:,3].astype(float)
    b.require((camera[:,2]>0).all(),'Projection culling requires the mesh in front of camera 58')
    uv=camera@k.astype(float).T
    uv=uv[:,:2]/uv[:,2:]
    points=uv[faces]
    lo=points.min(1)-1e-10
    hi=points.max(1)+1e-10
    origins,directions=rays(pose,k,w,w)
    depth=np.full(w*w,np.nan)
    normal=np.zeros((w*w,3))
    for y in range(w):
        row=np.flatnonzero((lo[:,1]<=y+.5)&(hi[:,1]>=y+.5))
        for x in range(w):
            selected=row[(lo[row,0]<=x+.5)&(hi[row,0]>=x+.5)]
            i=y*w+x
            hit=intersect(origins[i],directions[i],vertices,faces[selected]) if len(selected) else None
            if hit is not None:
                depth[i]=hit['depth'];normal[i]=-hit['raw_normal']
    for i in (3*w+20, 12*w+16, 20*w+14):
        witness=intersect(origins[i],directions[i],vertices,faces)
        b.require((witness is not None)==bool(np.isfinite(depth[i])), 'Projected culling differs from the unculled tracer')
        if witness is not None:
            np.testing.assert_allclose(depth[i],witness['depth'],atol=1e-10,rtol=0)
    return depth,normal


def camera_visibility(f, roots, evaluations, manifests):
    path=Path(f['acquisition'])/'geometry'
    cal=numeric(b.check(path/'calibrations-safe.npz',f['eval_files']['calibrations-safe.npz']))
    pose,k=cal['pose'][58],cal['K'][58].copy()
    k[:2]*=SIZE/128
    origins,directions=rays(pose,k,SIZE,SIZE)
    oracle_file=b.check(path/'mesh.ply',f['eval_files']['mesh.ply'])
    oracle_depth,oracle_normal=exact_center_rays(*mesh_arrays(oracle_file),pose,k)
    core=np.isfinite(oracle_depth).reshape(SIZE,SIZE)
    high=numeric(b.check(path/'rays/58.npz',f['eval_files']['rays/58.npz']))
    footprint=high['hit'].reshape(SIZE,4,SIZE,4).any(axis=(1,3))
    far=~binary_dilation(footprint|core,structure=np.ones((3,3),bool))
    matched={}
    for label,root in roots.items():
        matched[label]={}
        for row in evaluations[label]['steps']:
            step=row['step']
            base=root/'evaluate'/str(step)
            mesh=b.check(base/'candidate.ply',row['mesh'])
            depth,normal=exact_center_rays(*mesh_arrays(mesh),pose,k)
            probe=b.check(base/'raw-SDF-grid.npy',evaluations[label]['artifacts'][f'{step}/raw-SDF-grid.npy'])
            record=dict(depth=depth,normal=normal,field=probe)
            matched[label][step]=record
            manifests[label][str(step)]=dict(mesh=row['mesh'],raw_SDF=evaluations[label]['artifacts'][f'{step}/raw-SDF-grid.npy'])
    return core,far,oracle_depth,oracle_normal,origins,directions,matched


def measure_jpg(paths, core, far):
    records=[]; mask_stack=[]
    for step,path in paths.items():
        tiles=montage(path)
        n=tiles['normal'];code=n.max(axis=-1)
        # Use the visible final-row scalar tile as a surrogate only (see report).
        grayscale=tiles['last_left'].mean(-1)/255
        mask=(~core)&(code>=PRIMARY)
        mask_stack.append(mask)
        bright=mask&far
        ys,xs=np.nonzero(bright)
        row=dict(step=step,GT_background=int((~core).sum()),far_background=int(far.sum()),
                 bright_normal_background=int(mask.sum()),bright_normal_far=int(bright.sum()),
                 far_top=int((ys<SIZE//2).sum()),far_bottom=int((ys>=SIZE//2).sum()),
                 far_left=int((xs<SIZE//2).sum()),far_right=int((xs>=SIZE//2).sum()),
                 scalar_proxy_high_with_normal_background=int((mask&(grayscale>=.5)).sum()))
        for t in THRESHOLDS:
            row[f'far_at_{t}']=int((far&(code>=t)).sum())
            row[f'background_at_{t}']=int(((~core)&(code>=t)).sum())
        records.append(row)
    return records,np.stack(mask_stack)


def stats(x):
    return dict(distribution(x),mean=float(np.mean(x))) if len(x) else dict(count=0)


def grid_rays(field, origins, directions, selection):
    """Existing sampled SDF grid, with 513 trilinear samples along each ray."""
    d=directions[selection];o=origins[selection]
    center=-(d*o).sum(1)
    length2=1-((o+center[:,None]*d)**2).sum(1)
    inside=length2>0
    d,o,center,r=d[inside],o[inside],center[inside],np.sqrt(length2[inside])
    t=center[:,None]+r[:,None]*np.linspace(-1,1,513)[None,:]
    points=o[:,None,:]+d[:,None,:]*t[:,:,None]
    voxels=(points+1)*(511/2)
    sdf=map_coordinates(field,voxels.reshape(-1,3).T,order=1,mode='nearest',prefilter=False).reshape(len(d),513)
    # Central differences on the archived trilinear field are only an off-ray grid proxy.
    derivative=[]
    for axis in np.eye(3):
        uv=voxels.reshape(-1,3).T
        p=map_coordinates(field,uv+axis[:,None],order=1,mode='nearest',prefilter=False)
        m=map_coordinates(field,uv-axis[:,None],order=1,mode='nearest',prefilter=False)
        derivative.append(((p-m)/(4/511)).reshape(sdf.shape))
    norms=np.linalg.norm(np.stack(derivative,axis=-1),axis=-1)
    exact=norms[:,2:-2]  # avoid central differences at the sphere endpoints
    mat=dict(rays=int(selection.sum()),sphere_chords=int(inside.sum()),
             min_sdf=stats(sdf.min(1)),negative_chords=int((sdf.min(1)<-1e-5).sum()),
             descending_crossings=int(((sdf[:,:-1]>1e-5)&(sdf[:,1:]<-1e-5)).sum()),
             negative_exit=int((sdf[:,-1]<-1e-5).sum()),
             grad_norm=stats(exact.ravel()),chord_p95_eikonal=stats(np.quantile(abs(exact-1),.95,axis=1)))
    return mat


def endpoint_evidence(paths,trace, core,far,oracle_depth,oracle_normal,origins,directions):
    output={}
    for step,rec in trace.items():
        jpeg=montage(paths[step])
        normal=jpeg['normal'].reshape(-1,3).astype(float)
        bright=normal.max(1)>=PRIMARY
        opacity=jpeg['last_left'].mean(2).ravel()/255
        hit=np.isfinite(rec['depth'])
        ora=core.ravel()
        bg=~ora;art=bg&bright;common=hit&ora
        unit=normal*2/255-1
        unit/=np.linalg.norm(unit,axis=1,keepdims=True)
        angles=np.degrees(np.arccos(np.clip((rec['normal']*unit).sum(1),-1,1)))
        field=np.load(rec['field'],allow_pickle=False,mmap_mode='r')
        categories={'display_only_far':art&far.ravel()&~hit,
                    'quiet_far':far.ravel()&~bright&~hit,
                    'displayed_bg_mesh_hit':art&hit}
        output[step]=dict(raster=len(hit),oracle_fg=int(ora.sum()),mesh_fg=int(hit.sum()),
            missing=int((ora&~hit).sum()),excess=int((bg&hit).sum()),displayed_bg=int(art.sum()),
            displayed_bg_with_mesh=int((art&hit).sum()),displayed_bg_no_mesh=int((art&~hit).sum()),
            displayed_bg_high_scalar_proxy=int((art&(opacity>=.5)).sum()),
            displayed_bg_high_proxy_no_mesh=int((art&~hit&(opacity>=.5)).sum()),
            displayed_bg_no_mesh_low_scalar_proxy=int((art&~hit&(opacity<.5)).sum()),
            far_display_only=int((art&far.ravel()&~hit).sum()),
            foreground_depth_abs=stats(abs(rec['depth'][common]-oracle_depth[common])),
            common_mesh_oracle_normal_degrees=stats(np.degrees(np.arccos(np.clip(
                (rec['normal'][common]*oracle_normal[common]).sum(1),-1,1)))),
            native_jpeg_mesh_normal_degrees=stats(angles[common&bright]),
            grid={k:grid_rays(field,origins,directions,v) for k,v in categories.items()})
    return output


def archived_opacity(f, roots, evaluations):
    result={}
    for label,root in roots.items():
        result[label]={}
        for step in STEPS:
            rows=[]
            for c,panel in f['neural_panel'].items():
                draws=[]
                for draw in range(2):
                    name=f'{step}/neural/{c}-{draw}.npz'
                    draws.append(numeric(b.check(root/'evaluate'/name,evaluations[label]['artifacts'][name])))
                a,z=draws
                np.testing.assert_array_equal(a['indices'],panel['indices'])
                for key in ('indices','oracle_hit','mesh_hit','origins','directions'):
                    np.testing.assert_array_equal(a[key],z[key])
                rows.append(dict(oracle=a['oracle_hit'],hit=a['mesh_hit'],
                                 in_outer=np.isin(a['indices'],panel['strata']['outer_band']),
                                 fg=np.stack([d['fg_acc'] for d in draws],axis=1),
                                 total=np.stack([d['acc'] for d in draws],axis=1)))
            data={key:np.concatenate([r[key] for r in rows]) for key in rows[0]}
            out={}
            bg=~data['oracle'];miss=~data['hit']
            for name,sel in [('all_sampled_background',bg),('background_mesh_miss',bg&miss),
                             ('outer_band_mesh_miss',bg&miss&data['in_outer']),('background_mesh_hit',bg&~miss)]:
                x=data['fg'][sel]
                out[name]=dict(rays=int(sel.sum()),fg_acc_mean_draw=stats(x.mean(1)),
                           total_acc_mean_draw=stats(data['total'][sel].mean(1)),
                           both_fg_over={str(t):int((x>t).all(1).sum()) for t in (.1,.5,.9)},
                           exactly_one_fg_over_half=int(((x[:,0]>.5)^(x[:,1]>.5)).sum()),
                           both_total_over_half=int((data['total'][sel]>.5).all(1).sum()),
                           both_total_high_inner_low=int(((data['total'][sel]>.5)&(x<=.1)).all(1).sum()))
            result[label][step]=out
    return result


def summary_masks(stacks, far):
    output={}
    for label,stack in stacks.items():
        selections=(stack&far)[199:300]  # completed steps 200k–300k inclusive
        history=selections.sum(0)
        first=(selections[0]&selections[-1]).sum()
        final=selections[-1].sum()
        output[label]=dict(frames=len(selections),nonempty_frames=int(selections.any((1,2)).sum()),
                           median_outside=float(np.median(selections.sum((1,2)))),
                           never_present=int((far&(history==0)).sum()), ever_present=int((history>0).sum()),
                           persistent_10_percent=int((history>=11).sum()),
                           persistent_50_percent=int((history>=51).sum()),
                           present_at_200k_and_300k=int(first),at_300k=int(final))
    between=stacks[LABELS[0]][-1]&stacks[LABELS[1]][-1]&far
    output['both_at_300k']=int(between.sum())
    return output


def diagnostic_panel(stacks, core, far, matched, origins, directions):
    """Prospective indices for a separately approved numeric validation capture."""
    near_sphere=np.linalg.norm(np.cross(origins,directions),axis=1).reshape(SIZE,SIZE)<1
    interior=binary_erosion(core,structure=np.ones((3,3),bool))
    output={}
    for step in (15000,300000):
        pair=[np.isfinite(matched[name][step]['depth']).reshape(SIZE,SIZE) for name in LABELS]
        bright=stacks[LABELS[0]][step//1000-1]|stacks[LABELS[1]][step//1000-1]
        background=far&near_sphere&~pair[0]&~pair[1]
        sets=dict(bright_mesh_miss=background&bright,quiet_mesh_miss=background&~bright,
                  silhouette_disagreement=(core^pair[0])|(core^pair[1]),
                  interior_foreground=interior&pair[0]&pair[1])
        output[step]={}
        for key,x in sets.items():
            ix=np.flatnonzero(x)
            output[step][key]=ix[np.linspace(0,len(ix)-1,min(32,len(ix)),dtype=int)].tolist()
    return output


def text_series(root, receipt):
    d=root/'train'
    log=b.check(d/'logs/train.txt',receipt['artifacts']['logs/train.txt'])
    val=b.check(d/'logs/val.txt',receipt['artifacts']['logs/val.txt'])
    steps=np.arange(20,300001,20)
    tags=('loss_rgb','loss_eikonal','std','loss_occ','loss_mask','loss_curv','loss_opacity')
    values={tag:np.array([v for i,v in logged_metric(log,tag,20)]) for tag in tags}
    b.require(all(len(v)==len(steps) and np.isfinite(v).all() for v in values.values()),'Unexpected native log coverage')
    s=steps-1
    rgb_weight=np.where(s<=10000,3-2*np.cos(np.pi*s/5000),1.)
    values['rgb_unweighted_above_floor']=values['loss_rgb']/rgb_weight-np.sqrt(.001)
    values['steps']=steps
    values['psnr']=np.array(list(logged_metric(val,'val-psnr',1000)))
    mask=b.check(d/'mask-components.jsonl',receipt['artifacts']['mask-components.jsonl'])
    rows=[json.loads(line) for line in mask.read_text().splitlines()]
    rows=[r for r in rows if r['completed']%20==0]
    np.testing.assert_array_equal([r['completed'] for r in rows],steps)
    for key in ('weighted_foreground','weighted_background'):
        values[key]=np.array([r[key] for r in rows])
    return values


def native_figures(out, catalogues, broad, historical, core, far, stacks, matched):
    selected=(1000,3000,4000,5000,6000,10000,15000,30000,50000,100000,200000,300000)
    plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
    panels=[*catalogues.items(),('Broad O1¹',broad),('Thesis Bell²',historical)]
    fig,axes=plt.subplots(4,len(selected),figsize=(13,4.3),constrained_layout=True)
    for r,(name,paths) in enumerate(panels):
        for c,step in enumerate(selected):
            ax=axes[r,c]
            ax.imshow(montage(paths[step])['normal'],interpolation='nearest')
            ax.set(xticks=[],yticks=[])
            if r==0:ax.set_title(f'{step//1000}k')
            if c==0:ax.set_ylabel(name)
    fig.supxlabel('Completed updates (native filenames use the zero-based loop index)\n'
                 '¹ Camera 58 under broad illumination.   ² Historical 200 × 200 crop with unverified camera and producing configuration.')
    fig.savefig(out/'native-normals.pdf');plt.close(fig)
    fig,axes=plt.subplots(2,5,figsize=(9.5,4),constrained_layout=True)
    for i,(name,paths) in enumerate(catalogues.items()):
        rec=matched[name][300000]
        img=montage(paths[300000])
        a=stacks[name][-1]
        hit=np.isfinite(rec['depth']).reshape(SIZE,SIZE)
        marks=np.full((SIZE,SIZE,3),.96)
        marks[core]=.25
        marks[core&~hit]=(.25,.45,.80)
        marks[~core&hit]=(.85,.23,.20)
        colors=np.full((SIZE,SIZE,3),.96)
        colors[core]=.25
        colors[a&~hit]=(.83,.45,.13)
        colors[a&hit]=(.58,.05,.48)
        mesh=rec['normal'].reshape(SIZE,SIZE,3)
        images=(img['normal'],((mesh+1)/2)*hit[:,:,None],marks,colors,img['last_left'])
        titles=('Native normal','Mesh normal\nSame rays','Mesh support','Bright background\nNormal pixels','Final-row scalar tile¹')
        for j,(im,title) in enumerate(zip(images,titles)):
            ax=axes[i,j]
            ax.imshow(im,interpolation='nearest');ax.set(xticks=[],yticks=[])
            if i==0:ax.set_title(title)
            if j==0:ax.set_ylabel(name)
    fig.supxlabel('Mesh support  ·  blue missing, red excess     |     Normal classes  ·  orange mesh miss, purple mesh hit\n'
                 '¹ Archived grayscale tile, display proxy. See channel-layout qualification.')
    fig.savefig(out/'endpoint-spatial.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(8,2.9),constrained_layout=True)
    for ax,(name,stack) in zip(axes,catalogues.items()):
        pct=(stacks[name][199:]&far).mean(0)
        cm=ax.imshow(pct,vmin=0,vmax=1,cmap='inferno',interpolation='nearest')
        ax.contour(core,[.5],linewidths=.5,colors='white')
        ax.set(title=name,xticks=[],yticks=[])
    fig.colorbar(cm,ax=axes[:2],shrink=.7,label='Fraction of 200k–300k frames')
    for name,stack in stacks.items():
        ax=axes[2]
        cnt=(stack&far).sum((1,2))
        ax.plot(np.arange(1,301),cnt,label=name,lw=.9)
        ax.set(xlabel='Completed updates (thousands)',ylabel='Far-background normal pixels')
    axes[2].legend(frameon=False)
    fig.savefig(out/'persistence.pdf');plt.close(fig)
    fig,axes=plt.subplots(4,5,figsize=(9,7),constrained_layout=True)
    for row,step in enumerate((4000,5000,50000,300000)):
        for col,name in enumerate(LABELS):
            tiles=montage(catalogues[name][step])
            for offset,key in enumerate(('rgb','normal')):
                ax=axes[row,col*2+offset]
                ax.imshow(tiles[key],interpolation='nearest');ax.set(xticks=[],yticks=[])
                if row==0:ax.set_title(f'{name} {key}')
                if col==offset==0:ax.set_ylabel(f'{step//1000}k')
        ax=axes[row,4];ax.imshow(montage(catalogues[LABELS[0]][step])['target'],interpolation='nearest')
        ax.set(xticks=[],yticks=[])
        if row==0:ax.set_title('Shared native target')
    fig.savefig(out/'rgb-and-normal.pdf');plt.close(fig)


def trajectory_figure(out, series, receipts, opacity):
    fig,axes=plt.subplots(3,4,figsize=(12,7.5),constrained_layout=True)
    for name,values in series.items():
        step=values['steps']/1000
        block=lambda v: v.reshape(-1,50).mean(1)  # one point per thousand updates
        for ax,key in zip((axes[0,0],axes[0,1],axes[0,2],axes[1,0],axes[1,1]),
                          ('rgb_unweighted_above_floor','loss_mask','loss_opacity','loss_eikonal','loss_occ')):
            ax.plot(block(step),block(values[key]),label=name,lw=.8)
        ax=axes[1,2]
        ax.plot(block(step),block(values['std']),label=name,lw=.8)
        probes=receipts[name]['training_witnesses']
        axes[2,0].plot([p['completed']/1000 for p in probes],
                       [1e7*p['weighted_loss_components']['loss_curv'] for p in probes],'-o',ms=2,label=name)
        axes[2,1].plot(np.array(STEPS)/1000,[opacity[name][s]['background_mesh_miss']['fg_acc_mean_draw']['p95']
                                           for s in STEPS],'-o',ms=3,label=name)
    ax=axes[2,3]
    p=[q for q in receipts['Gate 24']['training_witnesses']]
    ax.plot([q['completed']/1000 for q in p],[q['appearance_head']['moment_weight']['value'] for q in p],
            '-o',ms=3,color='#A74932',label='Tensor weight norm')
    for name,values in series.items():
        block=lambda v: v.reshape(-1,50).mean(1)
        s=values['steps']-1
        lr=np.where(s<5000,.0005*s/5000,.0005*(.05+.95*(1+np.cos(np.pi*(s-5000)/295000))/2))
        axes[0,3].plot(block(s+1)/1000,block(lr),label=name,lw=.8)
        axes[1,3].plot(block(s+1)/1000,block(values['weighted_background']),label=name,lw=.8)
        axes[2,2].plot(block(s+1)/1000,block(values['weighted_foreground']),label=name,lw=.8)
    for ax,title in zip(axes.ravel(),('Unweighted RGB above floor','Weighted mask','Weighted opacity','Learning rate',
                        'Weighted Eikonal','Weighted occlusion','Recorded reciprocal inverse variance','Weighted background mask loss',
                        'Weighted curvature (×10⁷)','Foreground opacity p95 on mesh misses','Weighted foreground mask loss','Tensor head weight norm')):
        ax.set(xlabel='Completed updates (thousands)',title=title)
        for t in (5,15,20,30,50):ax.axvline(t,c='.82',lw=.55,zorder=0)
    axes[0,0].legend(frameon=False)
    fig.savefig(out/'optimization.pdf');plt.close(fig)


def main(out):
    f=b.plan(FREEZE)
    roots=dict(zip(LABELS,(Path(f['gate22_root']),Path(f['host_output']))))
    receipts={k:b.read(d/'train/training.json') for k,d in roots.items()}
    evaluations={k:b.read(d/'evaluate/evaluation.json') for k,d in roots.items()}
    catalogues={k:catalogue(d,receipts[k]) for k,d in roots.items()}
    histroot=Path('/home/isavand/paper/final_results/train_vis/bell_shape-val')
    historical={i:histroot/f'{i-1}-index-0.jpg' for i in catalogues[LABELS[0]]}
    broadroot=roots['Gate 22'].parent/'bell-background-opacity-gate11-a8d84c48f9a04864a659b10786bd23b9'
    broad_receipt=b.read(broadroot/'train/training.json')
    broad=catalogue(broadroot,broad_receipt)
    broad_calibration=numeric(broadroot/'training/calibrations.npz')
    l1_calibration=numeric(roots['Gate 22']/'training/calibrations.npz')
    for key in ('pose','K'):
        np.testing.assert_array_equal(broad_calibration[key][-1],l1_calibration[key][-1])
    b.require(broad_receipt['last_validation']['view']=='58','Unexpected broad validation view')
    assets={label:{} for label in LABELS}
    core,far,de,n,o,dirs,matched=camera_visibility(f,roots,evaluations,assets)
    visual={};stacks={}
    for name,paths in catalogues.items():visual[name],stacks[name]=measure_jpg(paths,core,far)
    results={label:endpoint_evidence(catalogues[label],matched[label],core,far,de,n,o,dirs) for label in LABELS}
    native_figures(out,catalogues,broad,historical,core,far,stacks,matched)
    opacity=archived_opacity(f,roots,evaluations)
    series={k:text_series(d,receipts[k]) for k,d in roots.items()}
    trajectory_figure(out,series,receipts,opacity)
    with (out/'normal-display-counts.csv').open('x',newline='') as stream:
        columns=['run',*visual[LABELS[0]][0]]
        w=csv.DictWriter(stream,fieldnames=columns,lineterminator='\n');w.writeheader()
        for name,rows in visual.items():w.writerows(dict(run=name,**r) for r in rows)
    chosen=(1000,3000,4000,5000,6000,10000,15000,30000,50000,100000,200000,300000)
    # Preserve the exact archive and file identifiers consumed by the retrospective.
    assets.update(historical_Bell={**{str(s):b.item(historical[s]) for s in chosen},
                                  'root':str(histroot),'producing_camera_unverified':True})
    assets['broad_O1']=dict(root=str(broadroot),training_receipt=b.item(broadroot/'train/training.json'),
                           montage_hashes={str(s):b.item(broad[s])['sha256'] for s in chosen},
                           camera58_calibration_equal=True)
    for name in LABELS:
        assets[name]['evidence_root']=str(roots[name])
        assets[name]['training_receipt']=b.item(roots[name]/'train/training.json')
        assets[name]['evaluation_receipt']=b.item(roots[name]/'evaluate/evaluation.json')
        assets[name]['montage_hashes']={str(s):b.item(p)['sha256'] for s,p in catalogues[name].items()}
    mesh_rays=dict(origins=o,directions=dirs,oracle_depth=de,oracle_normal=n,oracle_hit=core,far_background=far)
    for label,states in matched.items():
        for step,values in states.items():
            for channel in ('depth','normal'):
                mesh_rays[f'{label.replace(" ", "")}_{step}_{channel}']=values[channel]
    np.savez_compressed(out/'ray-witnesses.npz',**mesh_rays)
    extras={name:{s['step']:dict(negative_extension=s['negative_extension'],topology=s['topology_after'],
                       domain_face_exclusions=int(s['raw_mesh_layout']['faces']-s['cleanup']['domain_faces']),
                       sdf=s['SDF_gate']) for s in evaldoc['steps']} for name,evaldoc in evaluations.items()}
    blocks=(('early',1,5000),('post_warmup',5001,10000),('pre_variance_unfreeze',10001,15000),
            ('early_occ',20001,30000),('anneal',30001,50000),('late',200001,300000))
    training={}
    for name in LABELS:
        data=series[name];t=data['steps']
        training[name]={k:{metric:float(v[(t>=lo)&(t<=hi)].mean())
                           for metric,v in data.items() if metric not in ('steps','psnr')} for k,lo,hi in blocks}
        training[name]['native_probes']=receipts[name]['training_witnesses']
    b.write(out/'analysis.json',dict(camera=58,native_raster=SIZE,thresholds=THRESHOLDS,primary_threshold=PRIMARY,
        traces=results,late_mask_persistence=summary_masks(stacks,far),archived_fitting_opacity=opacity,
        archives=assets,raw_grid_and_mesh=extras,training=training,
        proposed_native_diagnostic_pixels=diagnostic_panel(stacks,core,far,matched,o,dirs)))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output',type=Path)
    main(ap.parse_args().output.resolve())
