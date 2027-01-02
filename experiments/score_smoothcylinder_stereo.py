"""Reference and original T-A comparisons after the fitting-only output is sealed."""
import time

import numpy as np
from PIL import Image

from benchmarks import bell_nero_gate29 as g
from benchmarks.bell_geometry_e11 import mesh_arrays
from experiments import smoothcylinder_depth_score as depth, smoothcylinder_stereo as stereo
from experiments import score_sphere_nero as mesh_score
from experiments.run_smoothcylinder_stereo import load_rgb, resolve
from infrastructure.signatures import require

REGIONS = ('top_cap','sidewall','rim_band')
CENTER = slice(1, None, 3)


def errors(delta):
    return dict(count=len(delta), signed_median=float(np.median(delta)) if len(delta) else None,
                absolute=dict(zip(('median','p90','p95'), map(float,np.quantile(np.abs(delta), [.5,.9,.95]))))
                if len(delta) else None)


def spatial(region, hit, rules):
    y,x = np.nonzero(region)
    total = len(x)
    cells = []
    if total:
        j = rules['grid']
        row = (y-y.min())*j//(np.ptp(y)+1)
        col = (x-x.min())*j//(np.ptp(x)+1)
        cell = row*j+col
        n = np.bincount(cell,minlength=j*j)
        k = np.bincount(cell[hit[y,x]],minlength=j*j)
        cells = [[int(a),int(b)] for a,b in zip(n,k) if a>=rules['eligible_cell']]
    occupied = sum(k>=rules['occupied_cell'] for _,k in cells)
    count = int((region&hit).sum())
    passed = (total>=rules['min_region_pixels'] and count>=rules['min_region_pixels']
              and count>=rules['min_coverage']*total and bool(cells)
              and occupied>=rules['min_cell_coverage']*len(cells))
    return dict(reference=total, accepted=count, eligible_cells=len(cells), occupied_cells=occupied, passed=passed)


def brightness_change(camera, valid, axial, panels, poses, K, rgb, source_depth):
    """Measure view-associated luma variation only at independently visible truth points."""
    y,x = np.nonzero(valid)
    pos = stereo.unproject(poses[camera], K, np.c_[x,y], axial[y,x])
    differences, counts = [], []
    for sources in panels:
        delta = []
        for source in sources:
            uv,z = stereo.project(poses[source], K, pos)
            u,v = np.rint(uv).astype(int).T
            inside = (z>0) & (u>=0) & (v>=0) & (u<stereo.SIZE) & (v<stereo.SIZE)
            i = np.flatnonzero(inside)
            mapped = source_depth[source][v[i],u[i]]
            change = np.abs(z[i]-mapped)*np.linalg.norm(stereo.optical(K,uv[i]),axis=1)
            j = i[np.isfinite(mapped) & (change<=stereo.RULES['ray_tolerance'])]
            view = np.full(len(x),np.nan,np.float32)
            view[j] = np.abs(rgb[source][v[j],u[j]]-rgb[camera][y[j],x[j]])
            delta.append(view)
        views = np.stack(delta,axis=1)
        differences.append(views)
        counts.append(np.isfinite(views).sum(1))
    both = (counts[0]>=2)&(counts[1]>=2)
    image = np.full(valid.shape,np.nan,np.float32)
    image[y[both],x[both]] = np.nanmedian(np.concatenate(differences,axis=1)[both],axis=1)
    return image


def score(f, output, identity):
    import open3d as o3d

    start = time.monotonic()
    capture = g.read(output/'acquisition.json')
    fit = f['fitting']
    require(all(capture[k] == v for k,v in identity.items()) and capture['inputs'] == fit,
            'Detached stereo acquisition')
    require(set(capture['targets']) == set(map(str,fit['panel']))
            and set(capture['maps']) == {f'{lane}-{camera}.npz' for lane,views in fit['lanes'].items() for camera in views},
            'Incomplete stereo inventory')
    for name, item in capture['maps'].items():
        g.check(output/'maps'/name,item)
    K = stereo.map_matrix(np.asarray(fit['K']))
    poses = {c:np.asarray(p) for c,p in fit['poses'].items()}
    rgb_full = load_rgb(fit)
    rgb = {c:stereo.gray(image) for c,image in rgb_full.items()}
    refs = {}
    for c, meta in f['evaluation']['depth'].items():
        with Image.open(resolve(meta)) as im:
            codes = np.asarray(im)[CENTER,CENTER]
        refs[c] = np.where(codes<65535,codes*(depth.SCALE/65535),np.nan)

    db,_ = mesh_score.scene(o3d,*mesh_arrays(resolve(f['evaluation']['original_ta'])),4)
    size = stereo.SIZE
    y,x = np.indices((size,size))
    pixels = np.c_[x.ravel(),y.ravel()]
    rules = f['screen']
    rows, examples = {}, {}
    for ci,camera in enumerate(map(str,fit['panel'])):
        pose = poses[camera]
        with Image.open(resolve(f['evaluation']['depth'][camera])) as im:
            reference,z,_,regions = depth.depth_reference(np.asarray(im),pose,np.asarray(fit['K']))
        target = z[CENTER,CENTER]
        support = reference[CENTER,CENTER]
        regions = {r:regions[r][CENTER,CENTER] & support for r in REGIONS}
        file = g.check(output/f'target-{camera}.npz',capture['targets'][camera])
        with np.load(file,allow_pickle=False) as arrays:
            estimate,gap = arrays['z'],arrays['ray_gap']
        valid = np.isfinite(estimate)&(estimate>0)
        origin = -pose[:,:3].T @ pose[:,3]
        direction = stereo.optical(K,pixels) @ pose[:,:3]
        direction /= np.linalg.norm(direction,axis=1,keepdims=True)
        rays = np.column_stack((np.broadcast_to(origin,direction.shape),direction)).astype(np.float32)
        distance,_,_ = mesh_score.cast(db,rays,o3d,4)
        proxy = (distance*(direction @ pose[2,:3])).reshape(size,size)
        clean = support & valid
        common = clean & np.isfinite(proxy)
        light_change = brightness_change(camera,support,target,
            [[str(i) for i in fit['lanes'][label][camera]] for label in ('A','B')],poses,K,rgb,refs)
        lane_only = {}
        for lane in ('A','B'):
            with np.load(output/'maps'/f'{lane}-{camera}.npz',allow_pickle=False) as a:
                lane_only[lane] = a['z']>0
        regions['all'] = support
        row = rows[camera] = dict(accepted=int(valid.sum()), excess=int((valid&~support).sum()),
                                  finite_lane_gap=int(np.isfinite(gap).sum()), regions={})
        for r, eligible in regions.items():
            match = common & eligible
            filtered = clean & eligible
            own_ta = np.isfinite(proxy) & eligible
            region = row['regions'][r] = dict(
                spatial=spatial(eligible,valid,rules),
                stereo=errors(estimate[filtered]-target[filtered]),
                original_ta=errors(proxy[own_ta]-target[own_ta]),
                stereo_common=errors(estimate[match]-target[match]),
                original_ta_common=errors(proxy[match]-target[match]), photometric=[])
            for lo,hi in zip(rules['brightness_edges'],rules['brightness_edges'][1:]):
                group = eligible & (light_change>=lo) & (light_change<hi)
                use = valid & group
                region['photometric'].append(dict(range=[lo,hi], reference=int(group.sum()), accepted=int(use.sum()),
                    lane_A=int((group&lane_only['A']).sum()),lane_B=int((group&lane_only['B']).sum()),
                    agreement=int((group&(gap<=stereo.RULES['ray_tolerance'])).sum()),
                    lane_gap=errors(gap[group & np.isfinite(gap)]), axial=errors(estimate[use]-target[use])))
            region['photometric_unqualified'] = int((eligible & ~np.isfinite(light_change)).sum())
            if r=='top_cap':
                ij = np.c_[x[match],y[match]]
                ref_points = stereo.unproject(pose,K,ij,target[match])
                for name, field in (('cap_height_stereo',estimate),('cap_height_ta',proxy)):
                    points = stereo.unproject(pose,K,ij,field[match])
                    region[name] = errors(points[:,2]-ref_points[:,2])
        if ci in (0,3,7):
            examples[camera] = [rgb_full[camera],light_change,np.where(valid,estimate,np.nan),
                                np.where(clean,estimate-target,np.nan),np.where(common,proxy-target,np.nan)]
    n = sum(r['accepted'] for r in rows.values())
    precision = sum(r['accepted']-r['excess'] for r in rows.values())/max(n,1)
    decision = {}
    for name in REGIONS:
        region = [r['regions'][name] for r in rows.values() if r['regions'][name]['spatial']['reference']>=rules['min_region_pixels']]
        passing = [r for r in region if r['spatial']['passed'] and r['stereo']['absolute']['median']<=rules['depth_median_max']
                   and r['stereo']['absolute']['p90']<=rules['depth_p90_max']]
        matched = [r for r in passing if r['stereo_common']['count']>=rules['min_region_pixels']]
        gain = (float(np.median([r['original_ta_common']['absolute']['median']-r['stereo_common']['absolute']['median']
                                for r in matched])) if matched else None)
        decision[name] = dict(eligible=len(region), passing=len(passing), matched=len(matched), matched_median_gain=gain,
            passed=len(region)>=rules['min_eligible_views'] and len(passing)>=rules['min_passing_fraction']*len(region))
    admitted = (precision>=rules['min_consensus_precision'] and all(d['passed'] for d in decision.values())
                and decision['top_cap']['matched']>=rules['min_eligible_views']
                and decision['top_cap']['matched_median_gain']>=rules['cap_improvement_min'])
    draw(output,examples)
    g.write(output/'evaluation.json',dict(identity, acquisition=g.item(output/'acquisition.json'),
            status='promising_for_further_review' if admitted else 'insufficient_for_depth_supervision',
            reference_precision=precision, decision=decision, views=rows, offline_mesh_rays=len(rows)*size**2,
            wall_seconds=time.monotonic()-start, figure=g.item(output/'stereo-feasibility.png')))


def draw(root,examples):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes = plt.subplots(len(examples),5,figsize=(11,6.5),layout='constrained')
    for i,(camera,panels) in enumerate(examples.items()):
        for j,(ax,image) in enumerate(zip(axes[i],panels)):
            opts = ({},dict(cmap='magma',vmin=0,vmax=.3),dict(cmap='viridis',vmin=1.5,vmax=2.3),
                    dict(cmap='coolwarm',vmin=-.05,vmax=.05),dict(cmap='coolwarm',vmin=-.05,vmax=.05))[j]
            artist = ax.imshow(image,**opts)
            if i==0 and j:
                fig.colorbar(artist,ax=ax,shrink=.65)
            ax.set(xticks=[],yticks=[])
        axes[i,0].set_ylabel(f'Camera {camera}')
    for ax,title in zip(axes[0],('Fitting RGB','Visible luma change','Stereo axial depth','Stereo depth error','T-A matched error')):
        ax.set_title(title)
    fig.savefig(root/'stereo-feasibility.png',dpi=175)
    plt.close(fig)
