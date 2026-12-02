"""Split-safe observation inventories for the same-acquisition Bell experiment."""
import hashlib
from pathlib import Path

import numpy as np

from benchmarks import bell_geometry_gate11 as geometry
from benchmarks import bell_illumination_gate15 as light
from benchmarks.bell_e11 import linear_to_srgb
from infrastructure.signatures import require

ROOT = geometry.ROOT
FREEZE = 'docs/protocols/BELL_PRACTICAL_GATE22_V1.freeze.json'
PROTOCOL = 'bell-practical-l1-gate22-v1'
VARIANT = 'G_background_opacity_image_mask_L1'
read, write, item, check = geometry.read, geometry.write, geometry.item, geometry.check


def indices_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype='<i8').tobytes()).hexdigest()


def partition(hit, labels, archived):
    require(hit.shape == (128**2,) and hit.dtype == np.bool_, 'Invalid Bell raster')
    ids = np.flatnonzero(hit)
    require(np.array_equal(ids, labels) and archived.dtype == np.int64 and archived.ndim == 1
            and np.array_equal(archived, np.unique(archived)) and np.isin(archived, ids).all(),
            'Label, primary-hit or archived row inventory differs')
    return np.setdiff1d(ids, archived, assume_unique=True)


def assemble(hit, archived, generated):
    missing = partition(hit, np.flatnonzero(hit), archived['pixels'])
    require(np.array_equal(missing, generated['pixels']), 'Incomplete missing foreground coverage')
    components = np.zeros((2, len(hit), 1, 3, 3), np.float64)
    for state in (archived, generated):
        x = state['components']
        require(x.dtype == np.float64 and x.shape == (2, len(state['pixels']), 1, 3, 3)
                and np.isfinite(x).all() and (x >= 0).all()
                and np.array_equal(x[:,:,:,0] + x[:,:,:,1], x[:,:,:,2]), 'Invalid linear component array')
        components[:,state['pixels']] = x
    from experiments.bell_illumination_reference_gate15 import convergence
    gates = convergence(dict(components=components[:,hit]), ('true',))['true']
    require(all(v['passed'] for v in gates.values()), 'Assembled full-foreground convergence failed')
    rgb = components[1,:,0,2].reshape(128,128,3)
    png = linear_to_srgb(rgb)
    return rgb, png, gates


def image_mask(png):
    require(png.dtype == np.uint8 and png.shape == (128,128,3), 'Expected original sRGB raster')
    return png.any(axis=-1)


def plan(sha):
    require(geometry.digest(ROOT/FREEZE) == sha, 'Gate 22 freeze differs')
    new = read(ROOT/FREEZE)
    for name, identity in new['sources'].items():
        check(ROOT/name, identity)
    old = read(ROOT/geometry.FREEZE)
    return dict(old, **{**new, 'objective':dict(old['objective'], mask_semantics='visible sRGB above black'),
                        'train_files':{}})


def authorization(f, commit, sha):
    return dict(approved=True, protocol=PROTOCOL, commit=commit, freeze_sha256=sha,
                host_output=f['host_output'], image=f['image'], variant=VARIANT,
                phases=['acquisition','train','evaluate','verify'], launches=1, geometry_updates=300000,
                own_cpu_checkpoint_loads=5, material_updates=0, retries=0)


def material_observations(hit, position, normals, directions, linear_image):
    """Photometric inventory on a reconstructed raster, including excess positive-facing hits."""
    rgb = linear_image.reshape(-1,3)
    require(hit.shape==(128**2,) and hit.dtype==bool and
            position.shape==normals.shape==directions.shape==rgb.shape==(len(hit),3) and
            all(np.isfinite(x).all() for x in (rgb,directions,position[hit],normals[hit])) and
            (rgb>=0).all() and np.allclose(np.linalg.norm(normals[hit],axis=1),1,atol=2e-5,rtol=0),
            'Invalid reconstructed material inputs')
    outgoing = -directions.astype(float)
    outgoing /= np.linalg.norm(outgoing,axis=1,keepdims=True)
    ids = np.flatnonzero(hit & ((normals*outgoing).sum(1)>0))
    return dict(pixel_indices=ids,position=position[ids],normals=normals[ids],
                outgoing=outgoing[ids],linear_rgb=rgb[ids])
