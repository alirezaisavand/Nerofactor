"""Fingerprint the prospective fitting-only RGB stereo workload without running it."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audits.bear_depth_gate38 import FREEZE, PREPARATION, SIZE
from benchmarks.bell_nero_gate29 import check, item, read, write
from infrastructure.signatures import require

MAP_HW = (512, 384)
TARGET_ANGLE = 15.
ANGLE_LIMITS = (6., 35.)
SOURCE_ANGLE_LIMITS = (4., 50.)
PANEL_SOURCES = 4
SOURCE_SOURCES = 4
FRESH_OUTPUT = '/home/isavand/paper/evidence/bear-depth-gate38-mvs-v1-e2b62e6e7603c4cf3a802e109f1db86b'


def stereo_matrix(k):
    """Half-resolution edge-origin intrinsics expressed on integer MVS indices."""
    reduced = np.diag([MAP_HW[1]/SIZE[1], MAP_HW[0]/SIZE[0], 1.]) @ k
    reduced[:2, 2] -= .5
    return reduced


def ray_length(col_row, z, matrix):
    uv = np.asarray(col_row)
    hom = np.c_[uv,np.ones(len(uv))]
    optical = np.linalg.solve(matrix,hom.T).T
    return z * np.linalg.norm(optical,axis=1) / optical[:,2]


def worklists(ids, poses, panel):
    vectors = -np.einsum('cji,cj->ci', poses[:,:,:3], poses[:,:,3])
    unit = vectors / np.linalg.norm(vectors,axis=1,keepdims=True)
    angles = np.degrees(np.arccos(np.clip(unit@unit.T,-1.,1.)))
    idx = {int(c):i for i,c in enumerate(ids)}
    remaining = [int(c) for c in ids if int(c) not in panel]

    def nearest(c, eligible, num, limits):
        choices = [s for s in eligible if s!=c and limits[0]<=angles[idx[c],idx[s]]<=limits[1]]
        choices.sort(key=lambda s:(abs(angles[idx[c],idx[s]]-TARGET_ANGLE),s))
        require(len(choices)>=num,f'Insufficient calibration-only angular sources for camera {c}')
        return choices[:num]

    lanes = {}
    for j,name in enumerate(('A','B')):
        pool = remaining[j::2]
        targets = {c:nearest(c,pool,PANEL_SOURCES,ANGLE_LIMITS) for c in panel}
        used = sorted(set(s for sources in targets.values() for s in sources))
        # The reference panel never enters the source pools, including during source depth estimation.
        pairs = {**targets, **{c:nearest(c,used,SOURCE_SOURCES,SOURCE_ANGLE_LIMITS) for c in used}}
        lanes[name] = dict(source_views=used, targets=list(panel), worklist=[
            dict(camera=c,sources=ss, angles_deg=[float(angles[idx[c],idx[s]]) for s in ss]) for c,ss in pairs.items()])
    require(not set(lanes['A']['source_views'])&set(lanes['B']['source_views']), 'Stereo source pools overlap')
    return lanes


def proposal():
    f = read(FREEZE)
    panel_path = PREPARATION/'fitting-tray-panel.json'
    roi = read(panel_path)
    panel = sorted(map(int,roi['views']))
    fit = dict((c,n) for n,c in f['split']['train'])
    root = Path(f['acquisition_root'])
    intrinsic_path = check(root/'train/calibration.npz',f['acquisition_files']['train/calibration.npz'])
    with np.load(intrinsic_path,allow_pickle=False) as z:
        ids,names,pose,k = (z[n] for n in ('camera_ids','filenames','pose','K'))
    require(list(zip(ids.tolist(),names.tolist()))==list(fit.items()) and set(panel)<=fit.keys()
            and len(panel)==8 and len(fit)==86 and (k==k[0]).all(), 'Detached frozen camera list')
    pools = worklists(ids,pose,panel)
    used = set(panel)|set(pools['A']['source_views'])|set(pools['B']['source_views'])
    staged = {c:Path(fit[c]).with_suffix('.png').name for c in used}
    inputs = {str(c):dict(filename=fit[c],workspace_filename=staged[c],rgb=f['acquisition_files'][f'train/rgb/{fit[c]}'],
        mask=f['acquisition_files'][f'train/mask/{Path(fit[c]).stem}.png']) for c in sorted(used)}
    for p in pools.values():
        p['patch_match_cfg'] = '\n'.join(line for r in p['worklist'] for line in
                                       (staged[r['camera']],','.join(staged[s] for s in r['sources'])))+'\n'
    solves = sum(len(p['worklist']) for p in pools.values())
    idx = [i for i,c in enumerate(ids) if int(c) in used]
    depth_min = max(.01,float(pose[idx,2,3].min()-1.))
    depth_max = float(pose[idx,2,3].max()+1.)
    return dict(protocol='bear-fitting-stereo-gate38-proposal-v1', status='authorization_and_runtime_preflight_required',
        output=FRESH_OUTPUT, acquisition_root=str(root), acquisition_manifest=f['acquisition_manifest'],
        camera_file=item(intrinsic_path), geometry_freeze=item(FREEZE), roi=item(panel_path), inputs=inputs,
        camera_scope='Fitting RGB and masks only; frozen inherited COLMAP array and normalization from all views',
        rules=dict(panel_angle_to_origin_prior_deg=list(ANGLE_LIMITS),
                   source_angle_to_origin_prior_deg=list(SOURCE_ANGLE_LIMITS),target_angle_deg=TARGET_ANGLE,
                   partition='Alternate fitting ordinals after removing the eight panel references',
                   sort='Distance to target angle, then camera ID'),
        maps=dict(height=MAP_HW[0],width=MAP_HW[1],pixel_convention='integer MVS centers with shifted principal point',
                  K=stereo_matrix(k[0]).tolist(), resize='Pillow 11.2.1 BOX from 768 by 1024 to 384 by 512',
                  bounds='Positive optical Z covering the frozen normalized unit sphere at all staged poses'),
        workers=dict(version='pycolmap-cuda12==3.13.0', publishing_commit='0b31f98133b470eae62811b557dc2bcff1e4f9a5',
            wheel='pycolmap_cuda12-3.13.0-cp311-cp311-manylinux_2_34_x86_64.whl',
            wheel_sha256='b625b9b8696ce98e2cf1031f9e581f1ba33336ff4b68b74c7e3fa6b9f420bd43',
            wheel_url='https://files.pythonhosted.org/packages/3e/69/3c12caa61c965045284651b0b97781dc0531a0a52c6f3a22344338661302/pycolmap_cuda12-3.13.0-cp311-cp311-manylinux_2_34_x86_64.whl',
            runtime='CPython 3.11 x86_64 glibc >= 2.34; CUDA 12 compatible driver; pre-stage official wheel in isolated environment'),
        patch_match=dict(max_image_size=512, gpu_index='0', depth_min=depth_min,depth_max=depth_max,
                         window_radius=5,window_step=1,num_samples=15,num_iterations=5,
                         min_triangulation_angle=5., filter_min_triangulation_angle=5.,
                         filter_min_ncc=.20,filter_min_num_consistent=2,filter_geom_consistency_max_cost=1.0,
                         write_consistency_graph=True,allow_missing_files=False,cache_size=4.),
        passes=[dict(geom_consistency=False,filter=False,write_consistency_graph=False),
                dict(geom_consistency=True,filter=True,write_consistency_graph=True)],
        pools=pools, work=dict(stereo_calls=4,input_views=len(used),depth_map_jobs=2*solves,
                map_pixel_slots=2*solves*MAP_HW[0]*MAP_HW[1],
                source_slots_per_job=4, cpu_cross_lane_roundtrips_max=2*len(panel)*MAP_HW[0]*MAP_HW[1]*PANEL_SOURCES,
                checkpoint_loads=0,optimizer_updates=0,
                acquired_views_outside_fitting=0,learned_depth_inferences=0,reference_renders=0,retries=0),
        resources=dict(gpu='one A100, device 0',cpus=4,ram_GiB=32,output_GiB=4,seconds=3600,kill_grace_seconds=30),
        reliability=dict(agreement_ray_depth_maximum=.012,minimum_consistent_sources_per_pool=2,
            minimum_triangulation_deg=5.,max_roundtrip_pixel_error=1.,
            maximum_absolute_transferred_ray_depth_error=.012,mask_square_erosion_pixels_at_map_resolution=2,
            max_world_radius=.98,grid=[4,4],minimum_eligible_pixels_per_cell=16,
            minimum_reliable_pixels_per_occupied_cell=10,minimum_region_fraction_per_camera=.25,
            minimum_occupied_cell_fraction_per_camera=.50,minimum_reliable_pixels_per_region_per_camera=100,
            minimum_passing_cameras_per_region_of_eight=6,
            scales='Units are the inherited normalized world gauge. The two lanes share a reference image and camera calibration.'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    write(parser.parse_args().output,proposal())
