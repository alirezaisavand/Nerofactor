"""File-only acquisition checks. Opposite-pixel symmetry is a diagnostic, not ground truth."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT/'docs/results/publication_gate32/preparation-v1/sphere-acquisition.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    panel = json.loads(INVENTORY.read_bytes())
    root = Path(panel['root'])
    duplicate = Path('/home/isavand/nero/data/nerf_synthetic/sphere')
    counts = dict(files=0, identical_mirror=0, opaque_frames=0, uniform_corners=0)
    bg = []
    centers = []
    residuals = []
    sources = set()
    for filename, key in [('transforms_train.json', 'train_transforms'), ('transforms_test.json', 'nominal_test_transforms')]:
        assert sha(root/filename) == panel[key]['sha256']
    for row in panel['views']:
        arrays = {}
        for key, item in row['files'].items():
            name = item['path']
            assert sha(root/name) == item['sha256']
            counts['files'] += 1
            counts['identical_mirror'] += int((duplicate/name).exists() and sha(duplicate/name) == item['sha256'])
            with Image.open(root/name) as img:
                arrays[key] = np.array(img)
                sources.update(str(v) for v in img.info.values() if isinstance(v, str) and '.blend' in v)
        rgb = arrays['RGB']
        assert rgb.shape == (1080, 1080, 4)
        counts['opaque_frames'] += int(np.all(rgb[..., 3] == 255))
        corners = rgb[[0, -1, 0, -1], [0, 0, -1, -1], :3]
        counts['uniform_corners'] += int(np.all(corners == corners[0]))
        bg.append(corners)
        if row['id'] not in panel['prospective_split']['fitting']:
            continue
        dep = arrays['depth'].astype(float)
        mask = arrays['mask']
        if mask.ndim == 3:
            mask = mask[..., 0]
        centers.append(np.argwhere(mask > 127).mean(0))
        # The origin-directed cameras imply radial depth about the optical axis
        # for a concentric sphere. Use a fixed interior disc to avoid the edge.
        y, x = np.mgrid[245:836:4, 245:836:4]
        inside = (y - 540)**2 + (x - 540)**2 < 290**2
        y, x = y[inside], x[inside]
        ok = np.maximum.reduce([dep[y,x], dep[1079-y,1079-x], dep[1080-y,1080-x]]) < 65535
        residuals.append(np.stack([dep[y,x]-dep[k-y,k-x] for k in (1079,1080)], 1)[ok])
    errors = np.concatenate(residuals)
    mesh = {}
    for folder in [root.parents[2]/'final_results', duplicate.parents[2]/'final_results']:
        for path in sorted(folder.glob('meshes*/**/sphere*.ply')):
            mesh[str(path)] = sha(path)
    return dict(inventory_sha256=sha(INVENTORY), **counts, metadata=sorted(sources), meshes=mesh,
                unique_corner_colors=len(np.unique(np.reshape(bg, (-1,3)), axis=0)),
                mask_center_index_yx_median=np.median(centers, axis=0).tolist(),
                fitting_opposite_depth_pairs_per_convention=len(errors),
                rms_codes_by_center_index=dict(zip(('539.5','540'),np.sqrt(np.mean(errors**2, axis=0)))),
                median_abs_codes_by_center_index=dict(zip(('539.5','540'),np.median(abs(errors), axis=0))))


if __name__ == '__main__':
    print(json.dumps(check(), indent=2, sort_keys=True))
