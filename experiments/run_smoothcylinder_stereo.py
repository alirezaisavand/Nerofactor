"""One frozen Smoothcylinder stereo acquisition followed by offline depth scoring."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
from PIL import Image

from benchmarks import bell_nero_gate29 as g, sphere_pair as pair
from experiments import smoothcylinder_stereo as stereo
from infrastructure.signatures import require

ROOT = g.ROOT
PROTOCOL = 'smoothcylinder-stereo-feasibility-v1'
FREEZE = ROOT/'docs/protocols/SMOOTHCYLINDER_STEREO_FEASIBILITY_V1.freeze.json'
OUTPUT = Path('/home/isavand/paper/evidence/smoothcylinder-stereo-feasibility-v1-71d15b03217046f8a3a4495d7cbaf62e')
RESOURCES = dict(cpus=4, address_space_GiB=16, output_MiB=512, seconds=3600, kill_grace=30)
PACKAGES = ('numpy', 'opencv-python', 'pillow', 'open3d', 'matplotlib')
SCREEN = dict(grid=4, eligible_cell=16, occupied_cell=10, min_region_pixels=100,
              min_coverage=.25, min_cell_coverage=.5, min_passing_fraction=.75,
              min_eligible_views=4, min_consensus_precision=.90, depth_median_max=.012,
              depth_p90_max=.030, cap_improvement_min=.005, brightness_edges=[0., .05, .15, 1.001])


def proposal():
    from experiments import run_smoothcylinder_transfer as transfer
    audit = g.read(ROOT/transfer.AUDIT)
    source = Path(audit['root'])
    cameras = json.loads(transfer.camera_transport(audit)[0])
    panel = list(pair.FIT[::11][:8])
    lanes = stereo.worklists(cameras, panel)
    receivers = set(k for lane in lanes.values() for k in lane)
    used = sorted(set(map(int, receivers)) | {s for lane in lanes.values() for v in lane.values() for s in v})
    require(set(used) <= set(pair.FIT), 'Unexpected non-fitting camera')
    images = {str(i): dict(path=str(source/f'train/{i:04d}.png'), identity=audit['files'][f'train/{i:04d}.png'])
              for i in used}
    poses = [np.array(cameras[str(i)][0]) for i in used]
    K = np.asarray(cameras[str(used[0])][1])
    require(all(np.array_equal(cameras[str(i)][1], K) for i in used), 'Expected shared calibration')
    depth_bounds = [min(p[2,3] for p in poses)-1., max(p[2,3] for p in poses)+1.]
    maps = sum(map(len, lanes.values()))
    slots = stereo.SIZE**2
    rays = len(panel)*slots
    source_checks = rays*2*stereo.SOURCES
    parent = g.read(ROOT/'docs/protocols/SMOOTHCYLINDER_CONSENSUS_SCREEN_V1.freeze.json')
    control = parent['control']
    mesh = dict(path=control['evaluate']+'/50000/candidate.ply',
                identity=control['evaluate_files']['50000/candidate.ply'])
    truth = {str(i): dict(path=str(source/f'depth/Image{i:04}.png'),
                          identity=audit['files'][f'depth/Image{i:04}.png']) for i in used}
    return dict(protocol=PROTOCOL, output=str(OUTPUT), resources=RESOURCES,
                packages={p:version(p) for p in PACKAGES}, screen=SCREEN,
                work=dict(maps=maps, map_pixel_slots=maps*slots, plane_source_warps=maps*stereo.RULES['planes']*stereo.SOURCES,
                          plane_source_pixel_slots=maps*slots*stereo.RULES['planes']*stereo.SOURCES,
                          perspective_warp_calls=2*maps*stereo.RULES['planes']*stereo.SOURCES,
                          reciprocal_attempts_max=source_checks, offline_photometric_transfers_max=source_checks,
                          offline_mesh_rays=rays, optimization_updates=0, gpu_calls=0, checkpoints=0, retries=0),
                fitting=dict(images=images, poses={str(i):cameras[str(i)][0] for i in used}, K=K.tolist(),
                             panel=panel, lanes=lanes, rules=stereo.RULES, raster=[stereo.SIZE]*2, depth_bounds=depth_bounds),
                evaluation=dict(depth=truth, original_ta=mesh),
                sources={n:g.item(ROOT/n) for n in (
                    'experiments/run_smoothcylinder_stereo.py','experiments/smoothcylinder_stereo.py',
                    'experiments/score_smoothcylinder_stereo.py','experiments/smoothcylinder_depth_score.py',
                    'experiments/run_smoothcylinder_stereo.sh', 'experiments/run_smoothcylinder_transfer.py',
                    'benchmarks/sphere_pair.py', 'experiments/score_sphere_nero.py',
                    'docs/protocols/SMOOTHCYLINDER_STEREO_FEASIBILITY_V1.md', transfer.AUDIT,
                    'docs/protocols/SMOOTHCYLINDER_CONSENSUS_SCREEN_V1.freeze.json',
                    'tests/test_smoothcylinder_stereo.py')})


def resolve(entry):
    return g.check(Path(entry['path']), entry['identity'])


def load_rgb(fitting):
    result = {}
    for camera, item in fitting['images'].items():
        with Image.open(resolve(item)) as image:
            require(image.size == (pair.SIZE, pair.SIZE) and image.mode in ('RGB', 'RGBA'), 'RGB raster changed')
            result[camera] = np.asarray(image.convert('RGB').resize((stereo.SIZE, stereo.SIZE), Image.Resampling.BOX))
    return result


def write_numeric(path, values):
    with path.open('xb') as stream:
        np.savez_compressed(stream, **values)
    return g.item(path)


def acquire(fitting, work, output, identity):
    start = time.monotonic()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    rgb = {c:stereo.gray(a) for c,a in load_rgb(fitting).items()}
    poses = {c:np.asarray(p) for c,p in fitting['poses'].items()}
    K = stereo.map_matrix(np.asarray(fitting['K']))
    lo, hi = fitting['depth_bounds']
    depth = np.linspace(1/hi, 1/lo, fitting['rules']['planes'])
    jobs = [(label, c, [str(x) for x in sources]) for label, lane in fitting['lanes'].items() for c, sources in lane.items()]
    require(len(jobs) == work['maps'], 'Unexpected map count')
    folder = output/'maps'
    folder.mkdir()
    def solve(job):
        label, c, src = job
        arrays = stereo.sweep(rgb[c], [rgb[s] for s in src], poses[c], [poses[s] for s in src], K, depth, fitting['rules'])
        return write_numeric(folder/f'{label}-{c}.npz', arrays), arrays['z']

    with ThreadPoolExecutor(max_workers=RESOURCES['cpus']) as pool:
        done = dict(zip(((lane,c) for lane,c,_ in jobs), pool.map(solve,jobs)))
    maps = {f'{lane}-{c}.npz':value[0] for (lane,c),value in done.items()}
    pair_rows, targets = {}, {}
    for camera in map(str, fitting['panel']):
        def donors(label):
            return [(poses[str(i)], done[(label,str(i))][1]) for i in fitting['lanes'][label][camera]]
        array, row = stereo.fuse(done['A',camera][1], done['B',camera][1], K, poses[camera], donors('A'), donors('B'))
        targets[camera] = write_numeric(output/f'target-{camera}.npz', array)
        pair_rows[camera] = row
    require(sum(r['roundtrip_attempts'] for r in pair_rows.values()) <= work['reciprocal_attempts_max'], 'Reciprocal budget')
    g.write(output/'acquisition.json', dict(identity, maps=maps, targets=targets, views=pair_rows,
                                           inputs=fitting, wall_seconds=time.monotonic()-start))


def authorization(f, commit, digest):
    return dict(approved=True, launches=1, protocol=PROTOCOL, commit=commit, freeze_sha256=digest,
                output=f['output'], work=f['work'], resources=f['resources'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('authorization', type=Path)
    args = parser.parse_args()
    commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    digest = g.digest(FREEZE)
    f = g.read(FREEZE)
    require(not subprocess.check_output(['git','status','--porcelain']), 'Run from the clean authorized checkout')
    require(g.read(args.authorization) == authorization(f, commit, digest)
            and f['protocol'] == PROTOCOL and f['output'] == str(OUTPUT)
            and f['resources'] == RESOURCES and f['screen'] == SCREEN
            and f['fitting']['rules'] == stereo.RULES, 'Detached stereo authorization')
    require({p:version(p) for p in PACKAGES} == f['packages']
            and len(os.sched_getaffinity(0)) == RESOURCES['cpus']
            and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Unexpected CPU runtime')
    for name, item in f['sources'].items():
        g.check(ROOT/name,item)
    OUTPUT.mkdir(exist_ok=False)
    identity = dict(protocol=PROTOCOL, commit=commit, freeze_sha256=digest,
                    authorization_sha256=g.digest(args.authorization))
    g.write(OUTPUT/'execution.json',dict(identity, freeze=f, authorization=g.read(args.authorization)))
    acquire(f['fitting'],f['work'],OUTPUT,identity)
    from experiments import score_smoothcylinder_stereo as offline
    offline.score(f,OUTPUT,identity)
    require(sum(p.stat().st_size for p in OUTPUT.rglob('*') if p.is_file()) <= RESOURCES['output_MiB']*2**20,
            'Output size ceiling')


if __name__ == '__main__':
    main()
