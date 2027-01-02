"""Fitting-only calibrated plane sweep and disjoint-source verification."""
import itertools

import cv2
import numpy as np

from benchmarks import sphere_pair as pair
from infrastructure.signatures import require

SIZE = 360
SOURCES = 4
RULES = dict(planes=192, patch=7, min_std=.02, min_ncc=.65, peak_margin=.03, peak_exclusion=2,
             point_angle_deg=5., ray_tolerance=.012, pixel_tolerance=1., min_sources=2)


def worklists(cameras, panel):
    ids = list(pair.FIT)
    pose = np.array([cameras[str(i)][0] for i in ids])
    centers = -np.einsum('nji,nj->ni', pose[:, :, :3], pose[:, :, 3])
    unit = centers/np.linalg.norm(centers, axis=1, keepdims=True)
    angle = np.degrees(np.arccos(np.clip(unit @ unit.T, -1, 1)))
    row = {c: i for i, c in enumerate(ids)}

    def select(camera, pool, low, high):
        candidates = sorted((abs(a-15.), other) for other in pool if other != camera
                            for a in [angle[row[camera], row[other]]] if low <= a <= high)
        require(len(candidates) >= SOURCES, f'Insufficient calibrated sources for {camera}')
        return [s for _, s in candidates[:SOURCES]]

    remaining = [i for i in ids if i not in panel]
    lanes = {}
    for lane, pool in zip(('A', 'B'), (remaining[::2], remaining[1::2])):
        work = {str(c): select(c, pool, 6., 55.) for c in panel}
        receivers = sorted(set(itertools.chain.from_iterable(work.values())))
        work.update({str(c): select(c, pool, 4., 60.) for c in receivers})
        lanes[lane] = work
    return lanes


def map_matrix(K):
    reduced = np.diag([SIZE/pair.SIZE, SIZE/pair.SIZE, 1.]) @ K
    reduced[:2, 2] -= .5
    return reduced


def optical(K, pixels):
    return np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(K).T


def unproject(pose, K, pixels, axial):
    return (optical(K, pixels)*axial[:, None] - pose[:, 3]) @ pose[:, :3]


def project(pose, K, points):
    camera = points @ pose[:, :3].T + pose[:, 3]
    hom = camera @ K.T
    return hom[:, :2]/np.where(hom[:, 2:] > 0, hom[:, 2:], 1.), camera[:, 2]


def gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)/255.


def box(x, patch):
    return cv2.blur(x, (patch, patch), borderType=cv2.BORDER_CONSTANT)


def sweep(reference, sources, pose, poses, K, inverse_depth, rules=RULES):
    """Best-two-source zero-mean NCC with a texture, peak and subpixel check."""
    h, w = reference.shape
    patch = rules['patch']
    mean = box(reference, patch)
    var = np.maximum(box(reference**2, patch)-mean**2, 0)
    valid_var = var >= rules['min_std']**2
    interior = np.zeros_like(valid_var)
    margin = patch//2
    interior[margin:h-margin, margin:w-margin] = True
    solid = np.ones_like(reference)
    py, px = np.indices((h,w), dtype=np.float32)
    inverse = np.linalg.inv(K)
    R = [p[:, :3] @ pose[:, :3].T for p in poses]
    t = [p[:, 3]-r @ pose[:, 3] for p, r in zip(poses, R)]
    hom = [K @ r @ inverse for r in R]
    delta = [K @ np.outer(v, [0., 0., 1.]) @ inverse for v in t]
    volume = np.empty((len(inverse_depth), h, w), np.float32)
    for j, inv in enumerate(inverse_depth):
        best = np.full((h, w), -2., np.float32)
        second = best.copy()
        for image, rotation, motion in zip(sources, hom, delta):
            H = rotation + inv*motion
            warp = cv2.warpPerspective(image, H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            support = cv2.warpPerspective(solid, H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            forward = H[2,0]*px + H[2,1]*py + H[2,2] > 0
            mu = box(warp, patch)
            variance = np.maximum(box(warp**2, patch)-mu**2, 0)
            score = (box(warp*reference, patch)-mu*mean)/np.sqrt(np.maximum(variance*var, 1e-12))
            valid = (interior & valid_var & (variance >= rules['min_std']**2)
                     & (box(support*forward, patch) >= 1-1e-6))
            score = np.where(valid, np.clip(score, -1., 1.), -2.)
            second = np.maximum(second, np.minimum(best, score))
            best = np.maximum(best, score)
        # The weaker of the two agreeing sources must independently meet the floor.
        volume[j] = second
    idx = volume.argmax(axis=0)
    y, x = np.indices(idx.shape)
    val = volume[idx, y, x].copy()
    left = volume[np.maximum(idx-1, 0), y, x].copy()
    right = volume[np.minimum(idx+1, len(inverse_depth)-1), y, x].copy()
    for d in range(-rules['peak_exclusion'], rules['peak_exclusion']+1):
        volume[np.clip(idx+d, 0, len(inverse_depth)-1), y, x] = -2.
    prominence = val-volume.max(axis=0)
    good = ((idx > 0) & (idx < len(inverse_depth)-1) & (val >= rules['min_ncc'])
            & (prominence >= rules['peak_margin']))
    curve = left-2*val+right
    offset = np.clip(.5*(left-right)/np.where(curve < -1e-6, curve, -1.), -.5, .5)
    offset[(left < -1) | (right < -1) | (curve >= -1e-6)] = 0.
    inv = inverse_depth[idx] + offset*(inverse_depth[1]-inverse_depth[0])
    return dict(z=np.where(good, 1/inv, 0.).astype(np.float32), ncc=val, peak_margin=prominence,
                textured=interior & valid_var)


def roundtrip(pixels, z, pose, source_pose, source_z, K, rules=RULES):
    """Both reference roundtrip and source first-hit agreement, in ray-length units."""
    target = unproject(pose, K, pixels, z)
    uv, expected_z = project(source_pose, K, target)
    x, y = np.rint(uv).astype(int).T
    h, w = source_z.shape
    inside = (expected_z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    ix = np.flatnonzero(inside)
    source_pixels = np.c_[x[ix], y[ix]]
    observed = source_z[y[ix], x[ix]]
    xyz = unproject(source_pose, K, source_pixels, observed)
    back, back_z = project(pose, K, xyz)
    c1, c2 = [-p[:, :3].T @ p[:, 3] for p in (pose, source_pose)]
    a, b = target[ix]-c1, target[ix]-c2
    cos = np.einsum('ij,ij->i', a, b)/np.maximum(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1), 1e-12)
    # Optical Z is converted using the optical-vector norm, not used as range.
    sz = (observed-expected_z[ix])*np.linalg.norm(optical(K, uv[ix]), axis=1)
    rz = (back_z-z[ix])*np.linalg.norm(optical(K, pixels[ix]), axis=1)
    limit = rules['ray_tolerance']
    occluded = (observed > 0) & (sz < -limit)
    passing = ((observed > 0) & (back_z > 0) & (np.abs(sz) <= limit) & (np.abs(rz) <= limit)
               & (np.linalg.norm(back-pixels[ix], axis=1) <= rules['pixel_tolerance'])
               & (cos <= np.cos(np.deg2rad(rules['point_angle_deg']))))
    result = np.zeros(len(z), bool)
    result[ix] = passing
    return result, int(occluded.sum())


def fuse(a, b, K, pose, donors_a, donors_b, rules=RULES):
    """Do not consult any reference scene geometry or spatial region."""
    both = (a > 0) & (b > 0)
    y, x = np.nonzero(both)
    pixels = np.c_[x, y]
    gap = np.abs(a[both]-b[both])*np.linalg.norm(optical(K, pixels), axis=1)
    votes, occluded = [], []
    for z, donors in ((a[both], donors_b), (b[both], donors_a)):
        count = np.zeros(len(z), np.uint8)
        occultations = 0
        for other_pose, other_z in donors:
            yes, hidden = roundtrip(pixels, z, pose, other_pose, other_z, K, rules)
            count += yes
            occultations += hidden
        votes.append(count)
        occluded.append(occultations)
    accepted = (gap <= rules['ray_tolerance']) & (votes[0] >= rules['min_sources']) & (votes[1] >= rules['min_sources'])
    z = np.zeros_like(a)
    z[y[accepted], x[accepted]] = .5*(a[both][accepted]+b[both][accepted])
    gap_map = np.full(a.shape, np.nan, np.float32)
    gap_map[both] = gap
    count_maps = np.zeros((2, *a.shape), np.uint8)
    count_maps[:, both] = votes
    return dict(z=z, ray_gap=gap_map, opposite_votes=count_maps), dict(
        positive_a=int((a>0).sum()), positive_b=int((b>0).sum()), both=int(both.sum()),
        agreeing=int((gap<=rules['ray_tolerance']).sum()), accepted=int(accepted.sum()),
        occluded_opposite_transfers=occluded, roundtrip_attempts=2*SOURCES*int(both.sum()))
