"""Gate 36 angles, fixed support accounting and publication panels from numeric predictions."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.bell_nero_gate29 import check, read, write
from experiments.analyze_bear_gate31 import metric_scene, visible
from experiments.analyze_bear_initialization_gate32 import region_masks
from experiments import stablenormal_gate36 as g
from infrastructure.signatures import require


def calibration(scene,name):
    with np.load(g.file(scene['calibration']),allow_pickle=False) as z:
        ids = z['camera_ids' if name=='bear' else 'source_camera_ids']
        require(len(set(ids.tolist()))==len(ids),'Duplicate calibrated camera')
        rows = {int(i):(g.proper_pose(p),k.astype(np.float64)) for i,p,k in zip(ids,z['pose'],z['K'])}
        if name=='bear':
            require({int(i):str(n) for i,n in zip(ids,z['filenames'])}==
                    {int(i):n for n,i in scene['fitting_split']},'Detached Bear fitting calibration')
    return rows


def geometry(scene,v,pose,k,meshes,name):
    h,w = scene['size']
    o,d = g.rays(pose,k,h,w)
    ray = np.column_stack((o,d))
    candidate = {}
    if name=='bear':
        from PIL import Image
        with Image.open(g.file(v['mask'])) as im:
            raw = np.asarray(im)
        require(raw.shape==(h,w) and np.isin(raw,[0,255]).all(),'Changed Bear binary mask')
        mask = raw.ravel()==255
        depth,sn = visible(meshes['scan'],ray)
        for method in ('A','D'):
            z,n = visible(meshes[method],ray)
            norm,valid = g.unit(-n)  # Gate 34/35 inward extracted winding.
            candidate[method] = (norm,np.isfinite(z)&valid)
        p = o+d*np.where(np.isfinite(depth),depth,0.)[:,None]
        regions = region_masks(p,sn,np.isfinite(depth))
    else:
        with np.load(g.file(v['rays']),allow_pickle=False) as z:
            depth,sn,mask,p = (z[k] for k in ('depth','normals','hit','positions'))
            require(np.max(abs(d-z['directions']))<=2e-6 and np.max(abs(o-z['origins']))<=2e-6,
                    'Bell calibration differs from saved pixel-centered rays')
        with np.load(g.file(v['labels']),allow_pickle=False) as z:
            ids,wid,metal = z['pixel_indices'],z['widths_major_minor'],z['metallic'].reshape(-1)
        require(np.array_equal(ids,np.flatnonzero(mask)),'Detached Bell physical labels')
        gap = np.zeros(len(mask))
        gap[ids] = (wid[:,0]-wid[:,1])/wid[:,0]
        reflective = np.zeros_like(mask)
        reflective[ids] = metal>=.5
        regions = dict(whole=mask,weak_anisotropy=mask&(gap<=.05),strong_anisotropy=mask&(gap>=.3),
                       metal_ge_half=reflective,grazing=mask&(np.einsum('ij,ij->i',sn,-d)<=.3))
    ref,valid = g.unit(sn)
    hit = mask.copy() if name=='bell' else np.isfinite(depth)
    front = np.einsum('ij,ij->i',ref,-d)>0.
    use = mask&hit&valid&front
    return dict(shape=(h,w),mask=mask,hit=hit,front=front,valid=valid,use=use,
                ref=ref,regions=regions,candidate=candidate,points=p)


def mutual_visibility(scene,source,target,mesh):
    """One exact reference ray per projected, front-facing target point."""
    inv = source['anchors']
    xyz,reference = inv['xyz'],inv['normal']
    pose,k = target['pose'],target['K']
    xy,positive = g.project(xyz,pose,k)
    h,w = scene['size']
    center = -pose[:,:3].T @ pose[:,3]
    direction = xyz-center
    lengths = np.linalg.norm(direction,axis=-1)
    d = direction/np.where(lengths>0.,lengths,1.)[:,None]
    front = (reference * -d).sum(axis=-1)>0.
    inside = positive & (xy[:,0]>=.5) & (xy[:,0]<w-.5) & (xy[:,1]>=.5) & (xy[:,1]<h-.5)
    ids = np.flatnonzero(inside & front & (lengths>0.))
    tape = np.column_stack((np.broadcast_to(center,(len(ids),3)),d[ids]))
    visible_target = np.zeros(len(xyz),bool)
    if len(ids):
        target_depth,_ = visible(mesh,tape)
        visible_target[ids] = abs(target_depth-lengths[ids])<=np.maximum(2e-5,2e-5*lengths[ids])
    return xy,visible_target,dict(sampled=len(xyz),projected_front=len(ids),
                                  support_visible=int(visible_target.sum()))


def compare_visible(xy,visible_target,pred_a,pred_b):
    n,valid = g.bilinear(pred_b['norm'],pred_b['support'],xy)
    eligible = visible_target & pred_a['support'] & valid
    values = g.angle(pred_a['norm'][eligible],n[eligible])
    return values,g.angles(values,visible_target.sum())


def panels(book,name,v,rgb,geom,pred):
    import matplotlib.pyplot as plt
    h,w = geom['shape']
    show = [('RGB '+key,im,None) for key,im in rgb.items()]
    def normal(label,values,support):
        show.append((label,np.where(support[:,None],(values+1.)*.5,.1).reshape(h,w,3),None))
    normal('Reference',geom['ref'],geom['use'])
    for label,(n,ok) in pred.items():
        normal(label,n,ok)
        use = geom['use']&ok
        errors = np.full(len(use),np.nan)
        errors[use] = g.angle(geom['ref'][use],n[use])
        show.append((label+' error',errors.reshape(h,w),'magma'))
    nrows = (len(show)+3)//4
    fig,axs = plt.subplots(nrows,4,figsize=(11,3.3*nrows),layout='constrained',squeeze=False)
    for ax,(label,array,cmap) in zip(axs.flat,show):
        artist = ax.imshow(array,cmap=cmap,vmin=0 if cmap else None,vmax=90 if cmap else None,interpolation='nearest')
        if cmap:
            fig.colorbar(artist,ax=ax,shrink=.62,label='degrees',extend='max')
        ax.set_title(label)
    for ax in axs.flat:
        ax.set_axis_off()
    fig.suptitle(f'{name.title()} fitting camera {v["camera"]}')
    book.savefig(fig,dpi=140)
    plt.close(fig)


def evaluate(f,out):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.backends.backend_pdf import PdfPages

    predictions = read(out/'predictions.json')
    require(predictions['replay_exact'] and predictions['calls']==f['inference']['max_calls']
            and set(predictions['records'])=={k for k,_,_ in g.keys(f)},'Detached inference inventory')
    report = {}
    cast_count = 0
    mutual_cast_count = 0
    for name in ('bear','bell'):
        scene = f[name]
        cameras = calibration(scene,name)
        meshes = {k:metric_scene(g.file(v))[0] for k,v in scene['meshes'].items()}
        records,stored = {},[]
        pooled = defaultdict(lambda:[0,[]])
        def measure(key,values,denom):
            entry = pooled[key]
            entry[0] += int(denom)
            entry[1].append(values)
            return g.angles(values,denom)
        with PdfPages(out/f'{name}-comparison.pdf') as book:
            for v in scene['views']:
                c = v['camera']
                pose,k = cameras[c]
                geom = geometry(scene,v,pose,k,meshes,name)
                if name=='bear':
                    cast_count += 3*len(geom['hit'])
                nref,ok = geom['ref'],geom['use']
                h,w = geom['shape']
                fields,images = {},{}
                for light,src in v['rgb'].items():
                    key = f'{name}-{c}-{light}'
                    row = predictions['records'][key]
                    with np.load(check(out/'predictions'/f'{key}.npz',row['file']),allow_pickle=False) as z:
                        n,usable = g.model_to_world(z['normal_model'],pose)
                        require(n.shape==(h,w,3) and usable.shape==z['valid'].shape,'Wrong prediction raster')
                        pred_ok = z['valid'].ravel() & usable.ravel()
                        require(int(z['valid'].sum())==row['valid'] and pred_ok.size==row['pixels'],'Detached prediction mask')
                    fields[light] = (n.reshape(-1,3),pred_ok)
                    images[light] = g.rgb_image(src)
                available = dict(fields,**geom['candidate'])
                shared = ok & np.logical_and.reduce([valid for _,valid in available.values()])
                scores = {}
                for method,(value,valid) in available.items():
                    field_scores = {}
                    for region,mask in geom['regions'].items():
                        refpix = ok&mask
                        for scope,sel in (('own',refpix&valid),('all_common',shared&mask)):
                            x = g.angle(nref[sel],value[sel])
                            field_scores.setdefault(scope,{})[region] = measure((method,scope,region),x,refpix.sum())
                    scores[method] = field_scores
                change = {}
                if name=='bell':
                    for region,mask in geom['regions'].items():
                        keep = shared&mask
                        x = g.angle(fields['L0'][0][keep],fields['L1'][0][keep])
                        change[region] = measure(('appearance_L0_L1','all_common',region),x,(ok&mask).sum())
                nview = np.flatnonzero(ok)
                stride = max(1,(len(nview)+g.POINTS_PER_PAIR-1)//g.POINTS_PER_PAIR)
                anchor = nview[::stride]
                stored.append(dict(camera=c,pose=pose,K=k,anchors=dict(xyz=geom['points'][anchor],normal=nref[anchor]),
                    source={light:dict(norm=n[anchor],support=(valid&ok)[anchor]) for light,(n,valid) in fields.items()},
                    target={light:dict(norm=n.reshape(h,w,3),support=(valid&ok).reshape(h,w)) for light,(n,valid) in fields.items()}))
                records[str(c)] = dict(raster=len(ok),mask=int(geom['mask'].sum()),reference_hits=int(geom['hit'].sum()),
                    mask_without_scan=int((geom['mask']&~geom['hit']).sum()),
                    scan_outside_mask=int((geom['hit']&~geom['mask']).sum()),
                    excluded_reference_backface=int((geom['mask']&geom['hit']&geom['valid']&~geom['front']).sum()),
                    invalid_reference=int((geom['mask']&geom['hit']&~geom['valid']).sum()),
                    eligible_reference=int(ok.sum()),common=int(shared.sum()),angles=scores,appearance=change)
                panels(book,name,v,images,geom,available)
        cross = {}
        cross_pooled = defaultdict(lambda:[0,[]])
        for a,b in zip(stored,stored[1:]):
            xy,mutual,counts = mutual_visibility(scene,a,b,meshes['scan'])
            item = {}
            for light,pa in a['source'].items():
                e,stats = compare_visible(xy,mutual,pa,b['target'][light])
                item[light] = stats
                group = cross_pooled[light]
                group[0] += counts['support_visible']
                group[1].append(e)
            mutual_cast_count += counts['projected_front']
            cross[f'{a["camera"]}->{b["camera"]}'] = dict(counts,angles=item)
        report[name] = dict(by_camera=records,pooled={'/'.join(k):g.angles(np.concatenate(v[1]),v[0]) for k,v in pooled.items()},
                            cross_view=cross,cross_pooled={k:g.angles(np.concatenate(v[1]),v[0]) for k,v in cross_pooled.items()})
    require(cast_count==f['work']['bear_closest_rays'] and mutual_cast_count<=f['work']['mutual_visibility_rays'],
            'Detached geometry evaluation work')
    write(out/'evaluation.json',dict(scenes=report,work=dict(bear_closest_rays=cast_count,mutual_visibility_rays=mutual_cast_count)))
