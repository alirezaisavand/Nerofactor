"""Expand sealed consensus to native pixels and score in a separate CPU phase."""
import argparse
import os
from pathlib import Path
import time

import numpy as np

from experiments import smoothcylinder_normal_consensus as archive
from infrastructure.signatures import require

g = archive.g
POLICY_FILE = archive.ROOT / 'docs/protocols/SMOOTHCYLINDER_CONSENSUS_SCREEN_V1.cpu.json'
ARCHIVE_RECEIPT = archive.ROOT / 'docs/results/anisotropic_geometry/smoothcylinder-normal-consensus-v1/construction.json'
OUTPUT = archive.OUTPUT.parent / 'smoothcylinder-consensus-screen-v1-cpu-2a4092bb252144eeab4b949754188a9e'
SIZE = archive.pair.SIZE


def expand(axis, confidence, size, stride, offset, pose, intrinsics, policy):
    """Interpolate coherent complete cells only, with no extrapolation."""
    samples = ((0, 0), (0, 1), (1, 0), (1, 1))
    h, w = confidence.shape
    corners = [axis[y:y+h-1, x:x+w-1] for y, x in samples]
    minimum = np.minimum.reduce([confidence[y:y+h-1, x:x+w-1] for y, x in samples])
    passing = minimum >= policy['min_confidence']
    cosine = np.cos(np.deg2rad(policy['max_corner_angle_deg']))
    for i, a in enumerate(corners):
        for b in corners[i+1:]:
            passing &= np.einsum('...i,...i->...', a, b) >= cosine

    row, col = np.nonzero(passing)
    dy, dx = np.indices((stride, stride), dtype=np.float32).reshape(2, -1) / stride
    blend = ((1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy)
    vector = sum(v[row, col, None, :]*scale[None, :, None] for v, scale in zip(corners, blend))
    vector = archive.normalized(vector).reshape(-1, 3)
    pixel = ((row[:, None]*stride + offset + (dy*stride).astype(int))*size
             + col[:, None]*stride + offset + (dx*stride).astype(int)).ravel()
    y, x = np.divmod(pixel, size)
    ray = np.column_stack(((x+.5-intrinsics[0, 2])/intrinsics[0, 0],
                           (y+.5-intrinsics[1, 2])/intrinsics[1, 1], np.ones(len(x)))) @ pose[:, :3]
    facing = np.einsum('ij,ij->i', -archive.normalized(ray), vector)
    lo, hi = policy['facing_min'], policy['facing_full']
    weight = np.clip((facing-lo)/(hi-lo), 0, 1) * np.repeat(minimum[row, col], stride**2)
    keep = weight > 0
    data = np.zeros((size**2, 4), dtype=np.float32)
    data[pixel[keep], :3] = vector[keep]
    data[pixel[keep], 3] = weight[keep]
    return data


def construct(output, policy):
    start = time.monotonic()
    output.mkdir(exist_ok=False)
    g.check(archive.OUTPUT / archive.CONSTRUCTION, g.item(ARCHIVE_RECEIPT))
    receipt = g.read(ARCHIVE_RECEIPT)
    cams = g.read(archive.file(receipt['inputs']['calibration']))
    require(set(receipt['files']) == set(archive.FITTING), 'Missing archived consensus camera')
    dest = output / 'targets.npy'
    targets = np.lib.format.open_memmap(dest, mode='w+', dtype=np.float32,
                                     shape=(len(archive.FITTING), SIZE**2, 4))
    require(dest.stat().st_size <= policy['cpu']['target_bytes_max'], 'Target byte ceiling')
    lattice = archive.LATTICE.ravel()
    records = {}
    for i, camera in enumerate(archive.FITTING):
        source = g.check(archive.OUTPUT / f'view-{camera}.npz', receipt['files'][camera])
        with np.load(source, allow_pickle=False) as z:
            sites = z['i']
            require(np.array_equal(sites, np.unique(sites)) and np.array_equal(lattice[sites], z['pixels']),
                    'Archived target pixel mismatch')
            valid = z['valid']
            axis, confidence = z['normal'][valid], z['confidence'][valid]
            require(np.allclose(np.linalg.norm(axis, axis=-1), 1., atol=2e-6)
                    and np.isfinite(confidence).all() and ((0 <= confidence) & (confidence <= 1)).all(),
                    'Invalid archived normal or confidence')
            dense = np.zeros((len(lattice), 4), np.float32)
            dense[sites[valid], :3] = axis
            dense[sites[valid], 3] = confidence
        pose, K = map(np.asarray, cams[camera])
        shape = archive.LATTICE.shape
        row = expand(dense[:, :3].reshape(*shape, 3), dense[:, 3].reshape(shape), SIZE,
                     archive.POLICY['stride'], archive.POLICY['lattice_offset'], pose, K, policy['construction'])
        targets[i] = row
        records[camera] = dict(admitted=int(np.count_nonzero(row[:, 3])),
                               weight_sum=float(row[:, 3].sum(dtype=np.float64)))
    targets.flush()
    g.write(output / 'targets.json', dict(protocol=policy['protocol'], policy=g.item(POLICY_FILE),
            construction=g.item(ARCHIVE_RECEIPT), raster=[SIZE, SIZE], cameras=list(archive.FITTING),
            file=g.item(dest), records=records, seconds=time.monotonic()-start))


def score(output, policy):
    from PIL import Image
    from experiments import smoothcylinder_depth_score as depth
    from experiments.score_smoothcylinder_normal_consensus import GATE, REGIONS

    start = time.monotonic()
    seal = g.read(output / 'targets.json')
    require(seal['policy'] == g.item(POLICY_FILE) and seal['construction'] == g.item(ARCHIVE_RECEIPT),
            'Detached sparse target seal')
    data = np.load(g.check(output / 'targets.npy', seal['file']), mmap_mode='r', allow_pickle=False)
    f = g.read(archive.ROOT / archive.FREEZE)
    src = f['inputs']
    cameras = g.read(archive.file(src['calibration']))
    original = g.read(archive.file(src['predictions_receipt']))
    rules = policy['admission']
    count_min = rules['min_view_region_reference']
    rows, panels = {}, {}
    confidence_errors = {r: [[] for _ in range(4)] for r in REGIONS}
    def stats(errors):
        return [float(x) for x in np.quantile(errors, [.5, .9, .95])] if len(errors) else None

    for i, camera in enumerate(archive.FITTING):
        pose, K = map(np.asarray, cameras[camera])
        with Image.open(archive.file(f['reference'][camera])) as image:
            support, axial, ref, regions = depth.depth_reference(np.asarray(image), pose, K)
        pos, ray = archive.pair.primary(pose, K, np.arange(SIZE**2))
        ref = ref.reshape(-1, 3)
        support = support.ravel() & np.isfinite(ref).all(-1)
        n, w = data[i, :, :3], data[i, :, 3]
        raw, valid_raw = archive.read_normal(Path(src['prediction_folder']), original['records'][camera])
        raw = archive.normals.model_to_world(raw, pose)[0].reshape(-1, 3)
        valid_raw = valid_raw.ravel() & (np.einsum('ij,ij->i', raw, -ray) >= archive.POLICY['receiver_facing'])
        valid = w > 0
        err = np.full(len(w), np.nan, np.float32)
        use = valid & support
        err[use] = archive.normals.angle(n[use], ref[use])
        regions = {k: regions[k].ravel() & support for k in REGIONS[1:]}
        rows[camera] = row = dict(elevation=float(np.rad2deg(np.arctan2(pos[2], np.linalg.norm(pos[:2])))),
                                  raster=seal['records'][camera], regions={})
        for name, region in dict(all=support, **regions).items():
            own = region & valid
            shared = own & valid_raw
            raw_error = archive.normals.angle(raw[shared], ref[shared])
            row['regions'][name] = dict(reference=int(region.sum()), targets=int(own.sum()),
                                       matched=int(shared.sum()), own=stats(err[own]),
                                       matched_target=stats(err[shared]), matched_raw=stats(raw_error))
            for j, (lo, hi) in enumerate(zip(GATE['confidence_edges'], GATE['confidence_edges'][1:])):
                confidence_errors[name][j].append(err[own & (w >= lo) & (w < hi)])
        pixels = np.flatnonzero(regions['top_cap'])
        factor = ray[pixels] @ pose[2, :3]
        points = pos + ray[pixels]*(axial.ravel()[pixels]/factor)[:, None]
        radius = np.linalg.norm(points[:, :2], axis=-1)
        row['annuli'] = []
        for lo, hi in zip(GATE['radial_edges'], GATE['radial_edges'][1:]):
            ring = pixels[(radius >= lo) & (radius < hi)]
            row['annuli'].append([len(ring), int(valid[ring].sum())])
        if camera in GATE['example_cameras']:
            optical = (n @ pose[:, :3].T).reshape(SIZE, SIZE, 3)*.5 + .5
            optical.reshape(-1, 3)[~valid] = .15
            panels[camera] = [optical, w.reshape(SIZE, SIZE), err.reshape(SIZE, SIZE)]
    def coverage(records):
        n = sum(r['reference'] for r in records)
        k = sum(r['targets'] for r in records)
        return dict(reference=n, targets=k, fraction=k/max(n, 1))

    whole = [row['regions']['all'] for row in rows.values()]
    raster_size = len(rows)*SIZE**2
    raster = sum(r['raster']['admitted'] for r in rows.values())/raster_size
    mean_weight = sum(r['raster']['weight_sum'] for r in rows.values())/raster_size
    overall = coverage(whole)
    distributed = sum(x['targets']/max(x['reference'], 1) >= rules['min_view_reference_coverage'] for x in whole)
    checks = dict(raster=raster >= rules['min_raster_fraction'], weight=mean_weight >= rules['min_mean_raster_weight'],
                  reference=overall['fraction'] >= rules['min_reference_coverage'],
                  views=distributed >= rules['min_distributed_views'])
    annuli = np.sum([r['annuli'] for r in rows.values()], axis=0)
    checks['annuli'] = bool(np.all((annuli[:, 0] > 0) & (annuli[:, 1] >= rules['min_cap_annulus_coverage']*annuli[:, 0])))
    elevation = []
    for lo, hi in zip(GATE['elevation_edges'], GATE['elevation_edges'][1:]):
        records = [r['regions']['top_cap'] for r in rows.values() if lo <= r['elevation'] < hi]
        eligible = sum(r['reference'] >= count_min for r in records)
        elevation.append(dict(range=[lo, hi], eligible=eligible, **coverage(records)))
    qualified = [x for x in elevation if x['eligible'] >= rules['min_elevation_views']]
    checks['elevation'] = bool(qualified) and all(x['fraction'] >= rules['min_cap_elevation_coverage'] for x in qualified)
    summary = {}
    for region in REGIONS:
        records = [r['regions'][region] for r in rows.values()]
        own = [r['own'] for r in records if r['targets'] >= count_min]
        shared = [r for r in records if r['matched'] >= count_min]
        gain = float(np.median([r['matched_raw'][1]-r['matched_target'][1] for r in shared])) if shared else None
        p90 = float(np.median(own, axis=0)[1]) if own else None
        summary[region] = dict(**coverage(records), own_views=len(own), matched_views=len(shared),
            matched=sum(r['matched'] for r in records), p90=p90, paired_p90_gain=gain,
            matched_raw_p90=float(np.median([r['matched_raw'][1] for r in shared])) if shared else None,
            matched_target_p90=float(np.median([r['matched_target'][1] for r in shared])) if shared else None,
            weight_bins=[dict(count=sum(map(len, group)), angles=stats(np.concatenate(group)))
                         for group in confidence_errors[region]])
        if region != 'all':
            short = {'top_cap':'cap', 'sidewall':'sidewall', 'rim_band':'rim'}[region]
            gain_min = rules['min_cap_paired_p90_gain_deg'] if short == 'cap' else -rules['max_sidewall_rim_paired_p90_harm_deg']
            checks[f'{short}_accuracy'] = (len(own) >= rules['min_matched_views']
                                          and p90 <= rules[f'{short}_p90_max_deg'])
            checks[f'{short}_paired'] = len(shared) >= rules['min_matched_views'] and gain >= gain_min
    g.write(output / 'evaluation.json', dict(policy=g.item(POLICY_FILE), targets=g.item(output/'targets.json'),
            admitted=all(checks.values()), checks=checks, raster_fraction=raster, mean_raster_weight=mean_weight,
            distributed_views=distributed, regions=summary, annuli=annuli.tolist(), elevation=elevation, views=rows,
            seconds=time.monotonic()-start))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(panels), 3, figsize=(7, 9), layout='constrained')
    for j, (camera, images) in enumerate(panels.items()):
        for k, image in enumerate(images):
            axes[j, k].imshow(image, cmap='magma', vmin=0, vmax=[1,1,30][k])
            axes[j, k].set(xticks=[], yticks=[])
        axes[j, 0].set_ylabel(f'Camera {camera}')
    for ax, label in zip(axes[0], ('Target, optical frame', 'Weight (0–1)', 'Error (0–30°)')):
        ax.set_title(label)
    fig.savefig(output/'targets.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('construct', 'score'))
    args = parser.parse_args()
    policy = g.read(POLICY_FILE)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and
            len(os.sched_getaffinity(0)) == policy['cpu']['threads'], 'Expected isolated four-core CPU process')
    (construct if args.phase == 'construct' else score)(OUTPUT, policy)


if __name__ == '__main__':
    main()
