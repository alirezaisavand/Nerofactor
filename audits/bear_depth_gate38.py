"""File-only Bear depth provenance and fitting-track coverage audit."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import sqlite3
import struct
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from plyfile import PlyData

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audits.bear_gate31 import GEOMETRY, SIZE, data, load_normalizer
from benchmarks.bell_nero_gate29 import check, item, read, write
from infrastructure.signatures import require
from infrastructure.stage_sources import ROOT

PREPARATION = ROOT/'docs/results/publication_gate38/depth-readiness-v1'
FREEZE = ROOT/'docs/protocols/BEAR_PRACTICAL_GATE31_V2.freeze.json'
CALIBRATION = ROOT/'docs/results/publication_gate31/preparation-v1/calibration-audit.json'
REGIONS = ('floor', 'inner_wall', 'rim')
PAIR_BASE = 2**31 - 1


def project(xyz, pose, intrinsic):
    optical = np.einsum('...ij,...j->...i', pose[..., :3], xyz) + pose[..., 3]
    scaled = np.einsum('...ij,...j->...i', intrinsic, optical)
    return scaled[..., :2] / scaled[..., 2:3], optical[..., 2]


def world_rays(xy, pose, intrinsic):
    centers = -np.einsum('...ji,...j->...i', pose[..., :3], pose[..., 3])
    optical = np.linalg.solve(intrinsic, np.c_[xy, np.ones(len(xy))][..., None])[..., 0]
    d = np.einsum('...ji,...j->...i', pose[..., :3], optical)
    return centers, d / np.linalg.norm(d, axis=1, keepdims=True)


def solve_point(centers, directions, condition_cap):
    # Orthogonal ray distances. Reject rank-deficient or ill-conditioned sets.
    pp = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    normal = pp.sum(axis=0)
    condition = np.linalg.cond(normal)
    if not np.isfinite(condition) or condition > condition_cap:
        return None
    return np.linalg.solve(normal, np.einsum('nij,nj->i', pp, centers)), float(condition)


def screen_track(xy, pose, intrinsic, rules):
    centers, directions = world_rays(xy, pose, intrinsic)
    caps = rules
    best_cos = float(np.min(directions @ directions.T))
    baseline = float(np.degrees(np.arccos(np.clip(best_cos, -1., 1.))))
    if baseline < caps['triangulation_angle_deg_minimum']:
        return 'low_angle', None
    solved = solve_point(centers, directions, caps['symmetric_ray_condition_number_maximum'])
    if solved is None:
        return 'ill_conditioned', None
    p, condition = solved
    if np.linalg.norm(p) > caps['fitted_point_radius_maximum_normalized']:
        return 'outside_domain', None
    uv, z = project(p, pose, intrinsic)
    depth = np.einsum('ij,ij->i', p-centers, directions)
    residual = np.linalg.norm(uv-xy, axis=1)
    if (z <= 0).any() or (depth <= 0).any() or np.median(residual) > caps['median_reprojection_px_maximum'] \
            or residual.max() > caps['per_view_reprojection_px_maximum']:
        return 'reprojection_or_cheirality', None
    changes, omitted_errors = [], []
    for j in range(len(xy)):
        keep = np.arange(len(xy)) != j
        fit = solve_point(centers[keep], directions[keep], caps['symmetric_ray_condition_number_maximum'])
        if fit is None:
            return 'leave_one_out', None
        estimate, _ = fit
        uv_omit, z_omit = project(estimate, pose[j], intrinsic[j])
        delta = np.dot(estimate-p, directions[j])
        pixel = np.linalg.norm(uv_omit-xy[j])
        if (z_omit <= 0 or not np.isfinite(pixel) or pixel > caps['leave_one_out_reprojection_px_maximum']
                or abs(delta) > caps['leave_one_out_ray_depth_change_maximum_normalized']):
            return 'leave_one_out', None
        omitted_errors.append(pixel)
        changes.append(abs(delta))
    return 'passed', dict(point=p, depth=depth, z=z, baseline=baseline, condition=condition,
                          max_error=float(residual.max()), max_loo_pixel=float(max(omitted_errors)),
                          max_loo_depth=float(max(changes)))


def quantiles(values):
    return np.quantile(values, [.05, .5, .95]).tolist() if len(values) else None


def fit_cameras(source, f, archive, images, camera):
    root = Path(f['acquisition_root'])
    path = check(root/'train/calibration.npz', f['acquisition_files']['train/calibration.npz'])
    with np.load(path, allow_pickle=False) as z:
        ids, names, pose, ks = (z[k] for k in ('camera_ids','filenames','pose','K'))
    fitting = [c for _,c in f['split']['train']]
    require(list(map(list,zip(names.tolist(),ids.tolist()))) == f['split']['train'] and len(fitting)==86,
            'Changed frozen fitting camera inventory')
    cloud = check(Path(source['normalization_support']['path']),
                  {k:source['normalization_support'][k] for k in ('sha256','bytes')})
    normalizer = load_normalizer(GEOMETRY/'dataset/database.py')
    normalizer.root, normalizer.object_name = str(cloud.parent), 'bear'
    normalizer.poses = {c:np.c_[images[c].qvec2rotmat(),images[c].tvec].astype(np.float32) for c in fitting}
    normalizer._normalize()
    pose_delta = float(np.max(abs(np.stack([normalizer.poses[c] for c in fitting])-pose)))
    require(pose_delta<=2e-7, 'Inherited normalized poses differ from fitting stage beyond float32 scale')
    f0,cx,cy = camera.params
    kraw = np.array([[f0,0,cx],[0,f0,cy],[0,0,1.]],np.float32)
    ratio = SIZE[0]/camera.height
    require(camera.model=='SIMPLE_PINHOLE' and (camera.width,camera.height)==(2736,3648)
            and ratio==SIZE[1]/camera.width and np.array_equal(np.diag([ratio,ratio,1.])@kraw,ks[0])
            and np.all(ks==ks[0]), 'Detached raw-to-staged optical calibration')
    transform = dict(rotation_world_to_bear=normalizer.R_rect.tolist(),
                     offset_before_scale=normalizer.offset_rect.tolist(),scale=normalizer.scale_rect)
    bound = archive['original_to_normalized']
    require(all(np.allclose(transform[n],bound[n],rtol=0,atol=2e-7) for n in bound),
            'Changed Bear normalization beyond float32 scale')
    return dict(zip(fitting,pose)),ks[0],ratio,bound,pose_delta


def db_inventory(path, fit):
    with sqlite3.connect(f'{path.as_uri()}?mode=ro&immutable=1', uri=True) as db:
        names = dict(db.execute('SELECT image_id, name FROM images'))
        require(fit <= names.keys(), 'Missing fitting IDs in archived database')
        features = sum(rows for i,rows in db.execute('SELECT image_id, rows FROM keypoints') if i in fit)
        counts = {}
        for table in ('matches','two_view_geometries'):
            pairs = Counter()
            occurrences = Counter()
            for pid,rows in db.execute(f'SELECT pair_id, rows FROM {table} WHERE rows>0'):
                key = 'both_fitting' if set(divmod(pid,PAIR_BASE)) <= fit else 'other'
                pairs[key] += 1
                occurrences[key] += rows
            counts[table] = dict(pairs=dict(pairs), correspondences=dict(occurrences))
    return dict(images=len(names),fitting_keypoints=features,**counts), names


def direct_pair_support(path, view, poses, k, candidates, caps, ratio):
    """Screen extra direct fitting matches, without inheriting sparse point coordinates."""
    results = {}
    with sqlite3.connect(f'{path.as_uri()}?mode=ro&immutable=1', uri=True) as db:
        for camera,q in view.items():
            n,w,blob = db.execute('SELECT rows,cols,data FROM keypoints WHERE image_id=?',(camera,)).fetchone()
            require(w>=2 and np.array_equal(np.frombuffer(blob,'<f4').reshape(n,w)[:,:2].astype(float)*ratio,
                                           q['xy']), 'Database and sparse keypoint order differ')
        for c,regions in candidates.items():
            # Image-only ROI membership was fixed before querying any match payloads.
            known = {int(i) for indices in regions.values() for i in indices}
            links = {i:{} for i in known}
            for s in sorted(set(view)-{c}):
                pair = PAIR_BASE*min(c,s)+max(c,s)
                found = db.execute('SELECT rows,cols,data FROM two_view_geometries WHERE pair_id=? AND rows>0',
                                   (pair,)).fetchone()
                if found is None:
                    continue
                n,w,blob = found
                require(w==2,'Unexpected verified match matrix')
                ordered = np.frombuffer(blob,'<u4').reshape(n,w)
                target_col,source_col = (0,1) if c<s else (1,0)
                target,source = ordered[:,target_col],ordered[:,source_col]
                require(np.all(target<len(view[c]['xy'])) and np.all(source<len(view[s]['xy'])),
                        'Verified pair has an invalid keypoint index')
                useful = np.isin(target,list(known)) & view[s]['fg'][source]
                for i,j in zip(target[useful],source[useful]):
                    links[int(i)].setdefault(s,set()).add(int(j))
            results[str(c)] = {}
            for region,indices in regions.items():
                counts = Counter()
                for i in indices:
                    sources = links[int(i)]
                    if not sources:
                        continue
                    counts['unique_reference_pixels_with_any_verified_fit_pair'] += 1
                    if len(sources)+1<caps['fitting_observations_per_track_minimum']:
                        counts['insufficient_distinct_fitting_cameras'] += 1
                        continue
                    if any(len(ids)!=1 for ids in sources.values()):
                        counts['ambiguous_source_match'] += 1
                        continue
                    seq = [(c,int(i)),*((s,next(iter(ids))) for s,ids in sources.items())]
                    xy = np.stack([view[camera]['xy'][j] for camera,j in seq])
                    pose = np.stack([poses[camera] for camera,_ in seq])
                    status,_ = screen_track(xy,pose,np.broadcast_to(k,(len(seq),3,3)),caps)
                    counts[status] += 1
                    if status=='passed' and view[c]['track'][i]<0:
                        counts['passed_without_archived_point'] += 1
                results[str(c)][region] = dict(counts)
    return results


def xyz(vertices):
    return np.ascontiguousarray(np.stack([vertices[k] for k in ('x','y','z')],axis=1),dtype='<f4')


def dense_inventory(root):
    full = root/'colmap/points.ply'
    vis = full.with_suffix('.ply.vis')
    crop = root/'object_point_cloud.ply'
    dense = xyz(PlyData.read(full,mmap='r')['vertex'].data)
    cropped = xyz(PlyData.read(crop,mmap='r')['vertex'].data)
    # Bitwise coordinate membership establishes a crop relationship, not its track provenance.
    in_box = np.all((dense>=cropped.min(0))&(dense<=cropped.max(0)),axis=1)
    def float_keys(a):
        return np.ascontiguousarray(a).view(np.dtype('V12')).reshape(-1)
    shared = np.isin(float_keys(cropped),float_keys(dense[in_box]))
    with vis.open('rb') as s:
        total, = struct.unpack('<Q',s.read(8))
        require(total==len(dense), 'Detached dense visibility and cloud point counts')
        ns, ids = [], set()
        for _ in range(8192):
            n, = struct.unpack('<I',s.read(4))
            require(0<n<=1024, 'Invalid dense visibility prefix')
            ns.append(n)
            ids.update(struct.unpack(f'<{n}I',s.read(4*n)))
    return dict(cloud=item(full), visibility_file=item(vis), crop=item(crop), points=len(dense),
                crop_points=len(cropped), crop_coordinates_exactly_in_full_cloud=int(shared.sum()),
                scope='First 8192 visibility records in file order; no recovered MVS image-index map or depth stack',
                prefix_visibility_views_p05_p50_p95=quantiles(ns), prefix_indices_range=[min(ids),max(ids)],
                prefix_distinct_view_indices=len(ids),
                depth_workspace_files=len(list((root/'colmap/dense').iterdir())))


def analyze(dest):
    from matplotlib.path import Path as Polygon
    from scientific_sources.geometry_g.colmap.read_write_model import (
        read_cameras_binary, read_images_binary, read_points3d_binary)

    source, f, archive = data(), read(FREEZE), read(CALIBRATION)
    panel = read(PREPARATION/'fitting-tray-panel.json')['views']
    caps = read(PREPARATION/'sparse-admission-rules.json')
    root = Path(source['root'])
    sparse = root/'colmap/sparse/0'
    cams = read_cameras_binary(check(sparse/'cameras.bin',source['calibration']['cameras.bin']))
    images = read_images_binary(check(sparse/'images.bin',source['calibration']['images.bin']))
    model_path = check(sparse/'points3D.bin',archive['track_file'])
    points = read_points3d_binary(model_path)
    fit = dict((i,n) for n,i in f['split']['train'])
    require(len(cams)==1 and len(images)==97 and set(map(int,panel))<=fit.keys()
            and all(images[c].name==n and images[c].camera_id==1 for c,n in fit.items()), 'Foreign Bear camera/ROI')
    database, db_names = db_inventory(root/'colmap/database.db',set(fit))
    require(all(db_names[k]==v for k,v in fit.items()), 'Database IDs differ from staged acquisition')
    poses,k,ratio,transform,pose_delta = fit_cameras(source,f,archive,images,cams[1])
    # Convert archival full-resolution edge-origin positions to delivered fitting pixels.
    view = {}
    normals = np.asarray(transform['rotation_world_to_bear'])
    offset = np.asarray(transform['offset_before_scale'])
    scale = float(transform['scale'])
    folder = Path(f['acquisition_root'])
    plate, admitted_for_plot, position_deltas = {}, {}, []
    for c,name in fit.items():
        im = images[c]
        keys = im.xys*ratio
        pixels = np.floor(keys).astype(int)
        on = (pixels[:,0]>=0)&(pixels[:,0]<SIZE[1])&(pixels[:,1]>=0)&(pixels[:,1]<SIZE[0])
        mask_path = f'train/mask/{Path(name).stem}.png'
        rgb_path = f'train/rgb/{name}'
        check(folder/rgb_path,f['acquisition_files'][rgb_path])
        with Image.open(check(folder/mask_path,f['acquisition_files'][mask_path])) as image:
            mask = np.asarray(image)==255
        require(mask.shape==SIZE, 'Changed Bear mask raster')
        inner = binary_erosion(mask,np.ones((3,3),bool),iterations=caps['observed_fitting_mask_interior_px'])
        fg = np.zeros(len(keys),bool)
        fg[on] = inner[pixels[on,1],pixels[on,0]]
        raw_idx = np.flatnonzero(im.point3D_ids>=0)
        tied = [points[int(im.point3D_ids[i])].xyz for i in raw_idx]
        raw_xyz = np.asarray(tied)
        world = scale*(raw_xyz+offset)@normals.T
        raw_face = np.c_[im.qvec2rotmat(),im.tvec]
        kraw = np.diag([1/ratio,1/ratio,1.])@k
        uv_before,z_before = project(raw_xyz,raw_face,kraw)
        uv_after,z_after = project(world,poses[c],k)
        require((z_before>0).all() and (z_after>0).all(),'Nonpositive archive camera depth')
        position_deltas.append((float(np.max(abs(uv_after-ratio*uv_before))),
                                float(np.max(abs(z_after-scale*z_before)))))
        error = np.linalg.norm(uv_after-keys[raw_idx],axis=1)
        view[c] = dict(xy=keys, track=im.point3D_ids, fg=fg, linked=raw_idx, residual=error,
                       mask_pixels=int(mask.sum()), eroded_fg_pixels=int(inner.sum()))
        if str(c) in panel:
            plate[c] = dict(mask=inner, source=folder/rgb_path)
            admitted_for_plot[c] = {}
    split_tracks, rejected = Counter(), Counter()
    lengths, parallax, p_error, loo_delta, archive_shift = [], [], [], [], []
    for ident,p in points.items():
        roles = [int(c) in fit for c in p.image_ids]
        split_tracks['fitting_only_members' if all(roles) else 'mixed_members' if any(roles) else 'nonfitting_only_members'] += 1
        selected = []
        for c,i in zip(p.image_ids,p.point2D_idxs):
            c,i = int(c),int(i)
            if c in fit:
                require(view[c]['track'][i]==ident, 'Broken 2D/3D track index reciprocity')
                if view[c]['fg'][i]:
                    selected.append((c,i))
        if len(selected) < caps['fitting_observations_per_track_minimum']:
            rejected['insufficient_fitting_mask_interior'] += 1
            continue
        if len({c for c,i in selected})!=len(selected):
            rejected['duplicate_fitting_camera'] += 1
            continue
        lengths.append(len(selected))
        xy = np.stack([view[c]['xy'][i] for c,i in selected])
        pose = np.stack([poses[c] for c,i in selected])
        code, record = screen_track(xy,pose,np.broadcast_to(k,(len(xy),3,3)),caps)
        rejected[code] += 1
        if record is None:
            continue
        parallax.append(record['baseline'])
        p_error.append(record['max_error'])
        loo_delta.append(record['max_loo_depth'])
        archive_shift.append(float(np.linalg.norm(record['point']-scale*(p.xyz+offset)@normals.T)))
        for j,(c,i) in enumerate(selected):
            if c in admitted_for_plot:
                admitted_for_plot[c][i] = (int(ident),float(record['depth'][j]))
    per_view = {}
    region_points = {r:set() for r in REGIONS}
    figure, pair_candidates = {}, {}
    for c,img in plate.items():
        q = view[c]
        fg = img['mask']
        figures, pair_candidates[c] = {}, {}
        metrics = {}
        for name in REGIONS:
            coords = np.array(panel[str(c)][name])
            path = Polygon(np.vstack((coords,coords[:1])))
            x0,y0 = np.floor(coords.min(0)).astype(int)
            x1,y1 = np.ceil(coords.max(0)).astype(int)
            require(0<=x0<x1<=SIZE[1] and 0<=y0<y1<=SIZE[0], 'Foreign ROI bounds')
            y,x = np.mgrid[y0:y1,x0:x1]
            use = path.contains_points(np.c_[x.ravel()+.5,y.ravel()+.5]) & fg[y.ravel(),x.ravel()]
            def cells(xy):
                return np.minimum(3,np.maximum(0,np.floor(4*(xy-[x0,y0])/[x1-x0,y1-y0]).astype(int)))@[1,4]
            active_cells = np.bincount(cells(np.c_[x.ravel()[use]+.5,y.ravel()[use]+.5]),minlength=16)
            region_pixels = path.contains_points(q['xy'])
            pair_candidates[c][name] = np.flatnonzero(region_pixels & q['fg'])
            archived = region_pixels & (q['track']>=0)
            selected = np.flatnonzero(archived & q['fg'])
            accepted = [int(i) for i in selected if i in admitted_for_plot[c]]
            ids = [admitted_for_plot[c][i][0] for i in accepted]
            depths = [admitted_for_plot[c][i][1] for i in accepted]
            region_points[name].update(ids)
            occupied = np.unique(cells(q['xy'][accepted]))
            valid_cells = np.flatnonzero(active_cells>=caps['minimum_roi_pixels_per_cell'])
            count = int(np.isin(valid_cells,occupied).sum())
            fraction = count/max(1,len(valid_cells))
            metrics[name] = dict(unmasked_roi_pixels=int(path.contains_points(np.c_[x.ravel()+.5,y.ravel()+.5]).sum()),
                                 roi_pixels=int(use.sum()), archived_tracks_before_mask=int(archived.sum()),
                                 raw_tracks=len(selected), screened_tracks=len(accepted),
                                 depth_p05_p50_p95_ray_units=quantiles(depths), eligible_cells=len(valid_cells),
                                 occupied_cells=count, occupied_fraction=fraction,
                                 passing=len(accepted)>=caps['minimum_anchors_per_roi_view'] and
                                     fraction>=caps['minimum_occupied_roi_cell_fraction_per_view'])
            figures[name] = dict(coords=coords,raw=q['xy'][selected],accepted=q['xy'][accepted],depth=depths)
        linked_fg = q['fg'][q['linked']]
        per_view[str(c)] = dict(camera_filename=fit[c], linked_track_pixels=int(len(q['linked'])),
            linked_fg=int(linked_fg.sum()), linked_outside_eroded_fg=int((~linked_fg).sum()),
            eroded_fg_pixels=q['eroded_fg_pixels'], regions=metrics)
        figure[c] = figures
    regions = {}
    for name in REGIONS:
        rows = [x['regions'][name] for x in per_view.values()]
        sums = {k:sum(x[k] for x in rows) for k in ('unmasked_roi_pixels','roi_pixels','archived_tracks_before_mask',
                                                   'raw_tracks','screened_tracks','passing')}
        unique = len(region_points[name])
        regions[name] = dict(**sums,unique_screened=unique,passing_all_criteria=
            sums['passing']>=caps['minimum_passing_views_per_region_of_eight'] and
            unique>=caps['minimum_unique_anchors_per_region'])
    pair_results = direct_pair_support(root/'colmap/database.db',view,poses,k,pair_candidates,caps,ratio)
    pair_totals = {}
    for name in REGIONS:
        counts = Counter()
        for row in pair_results.values():
            counts.update(row[name])
        pair_totals[name] = dict(counts)
    summary = dict(identities=dict(calibration=source['calibration'], normalized_camera=item(folder/'train/calibration.npz'),
        sparse_points=item(model_path), database=item(root/'colmap/database.db'), panel=item(PREPARATION/'fitting-tray-panel.json'),
        sparse_policy=item(PREPARATION/'sparse-admission-rules.json')), fitting=86, registered=97, database=database,
        normalization=transform, original_raster_hw=[3648,2736], target_raster_hw=list(SIZE), xy_scaling=ratio,
        recomputed_vs_staged_pose_max_abs=pose_delta,
        fitting_track_projection_delta_max_px=max(d[0] for d in position_deltas),
        fitting_track_optical_z_delta_max=max(d[1] for d in position_deltas), all_track_split_membership=dict(split_tracks),
        refit_classification=dict(rejected), fitting_fg_support_p05_p50_p95=quantiles(lengths),
        aggregate_fitting_track_observations=int(sum(len(q['linked']) for q in view.values())),
        aggregate_fitting_mask_interior_track_observations=int(sum(q['fg'][q['linked']].sum() for q in view.values())),
        registered_fitting_reprojection_px_p05_p50_p95=quantiles(np.concatenate([x['residual'] for x in view.values()])),
        all_surviving_tracks=dict(max_view_residual_px_p05_p50_p95=quantiles(p_error), max_ray_angle_deg_p05_p50_p95=quantiles(parallax),
            max_loo_ray_depth_change_p05_p50_p95=quantiles(loo_delta), xyz_shift_from_archived_p05_p50_p95=quantiles(archive_shift)),
        regions=regions, per_camera=per_view, archive_dense=dense_inventory(root),
        direct_fitting_pair_screen=dict(scope='Direct verified pairs from only the eight frozen panel reference views to other fitting views; one unique match per source; same triangulation and omitted-view screen. Counts are reference observations, not cross-view deduplicated 3D points.',
                                        regions=pair_totals,per_camera=pair_results),
        coverage_admitted=all(x['passing_all_criteria'] for x in regions.values()),
        provenance='Fit observations only in refits; original track grouping, calibrated poses and gauge inherited from all-view assets.')
    dest.mkdir(parents=False)
    write(dest/'depth-audit.json',summary)
    plot(dest,plate,figure,per_view)


def plot(dest,plate,figure,per_view):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon
    colors = dict(floor='#48dca1',inner_wall='#6acdfd',rim='#e8a642')
    fig,axes = plt.subplots(2,4,figsize=(11,6.2))
    fig.subplots_adjust(left=.015,right=.989,top=.88,bottom=.145,hspace=.24,wspace=.04)
    for c,ax in zip(plate,axes.flat):
        raw = np.asarray(Image.open(plate[c]['source']))
        ax.imshow(raw, origin='upper',extent=(0,SIZE[1],SIZE[0],0))
        all_points = []
        labels = []
        for region,row in figure[c].items():
            all_points.append(row['coords'])
            ax.add_patch(Polygon(row['coords'], closed=True, facecolor='none',edgecolor=colors[region],lw=1.35))
            for key,marker,size,color in [('raw','o',8,'#f7f6f3'),('accepted','x',32,'#ed3adc')]:
                xy = row[key]
                ax.scatter(xy[:,0],xy[:,1],s=size,c=color,marker=marker,lw=.8)
            met = per_view[str(c)]['regions'][region]
            labels.append(f"{met['screened_tracks']}/{met['raw_tracks']}")
        pts=np.concatenate(all_points)
        x0,y0=np.maximum(0,pts.min(0)-22)
        x1,y1=np.minimum(SIZE[::-1],pts.max(0)+22)
        ax.set_xlim(x0,x1)
        ax.set_ylim(y1,y0)
        ax.set_axis_off()
        ax.set_title(f"Camera {c}  ·  {'   '.join(labels)}",fontsize=9)
    keys = [Line2D([0],[0],color=colors[n],label=n.replace('_',' '),lw=2) for n in REGIONS]
    keys += [Line2D([0],[0],marker=m,markerfacecolor='white',color=c,label=n,linestyle='None')
             for m,c,n in [('o','#aaa','Archived track'),('x','#ed3adc','Passed fitting-ray screen')]]
    fig.suptitle('Bear tray depth support on fitting photographs',fontsize=14)
    fig.text(.5,.10,'Counts are screened / archived mask-interior observations for floor, inner wall, and rim.',
             ha='center',fontsize=9)
    fig.legend(handles=keys,ncol=5,loc='lower center',bbox_to_anchor=(.5,.03),frameon=False,fontsize=9)
    fig.savefig(dest/'tray-track-coverage.jpg',dpi=155,pil_kwargs={'quality':90,'optimize':True})
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path,help='Fresh audit output directory')
    analyze(parser.parse_args().output)
