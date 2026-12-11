"""File-only audit of the historical Sphere acquisition. No Blender or model imports."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.bell_nero_gate29 import item, write
from infrastructure.signatures import require


def audit(root):
    path = root / 'transforms_train.json'
    test_path = root / 'transforms_test.json'
    train, test = (json.loads(p.read_text()) for p in (path, test_path))
    ids = list(range(1, 101))
    frames = train['frames']
    require([f['file_path'].replace('\\', '/') for f in frames] ==
            [f'train/{i:04d}.png' for i in ids], 'Unexpected Sphere frame ordering')
    held = ids[9::10]
    fitting = [i for i in ids if i not in {*held, 5}]
    shape = (1080, 1080)
    poses = np.asarray([f['transform_matrix'] for f in frames], np.float64)
    R = poses[:, :3, :3]
    origins = poses[:, :3, 3] / 2
    orthogonal = float(abs(R @ R.transpose(0, 2, 1) - np.eye(3)).max())
    require(np.isfinite(poses).all() and np.all(poses[:, 3, :] == [0, 0, 0, 1])
            and orthogonal < 2e-6 and np.max(abs(np.linalg.det(R) - 1)) < 1e-6,
            'Invalid Sphere poses')
    focal = 540 / np.tan(train['camera_angle_x'] / 2)
    require(np.isfinite(focal) and focal > 0, 'Invalid Sphere focal length')
    rows = []
    design = {'ray_distance': [], 'axial': []}
    observed = []
    for i, pose in zip(ids, poses):
        paths = {'RGB': root / f'train/{i:04d}.png', 'mask': root / f'masks_train/{i:04d}.png',
                 'depth': root / f'depth/Image{i:04d}.png'}
        with Image.open(paths['RGB']) as im:
            require(im.mode == 'RGBA' and im.size == shape and int(im.info['Frame']) == i
                    and im.getchannel('A').getextrema() == (255, 255), 'Sphere alpha or frame changed')
        with Image.open(paths['mask']) as im:
            require(im.mode == 'L' and im.size == shape, 'Unexpected Sphere mask format')
            mask = np.asarray(im)
        with Image.open(paths['depth']) as im:
            require(im.mode.startswith('I') and im.size == shape and int(im.info['Frame']) == i
                    and im.info['File'].replace('\\', '/').endswith('/sphere_depth.blend'),
                    'Sphere depth frame, format or compositor provenance changed')
            depth = np.asarray(im)
        require(np.all((depth >= 0) & (depth <= 65535)), 'Expected 16-bit depth codes')
        positive = mask > 127
        nonsaturated = depth < 65535
        common = positive & nonsaturated
        counts = dict(mask=int(positive.sum()), non_saturated=int(nonsaturated.sum()), common=int(common.sum()),
                      mask_saturated=int((positive & ~nonsaturated).sum()),
                      non_saturated_outside_mask=int((~positive & nonsaturated).sum()))
        rows.append(dict(id=i, files={k: dict(path=str(p.relative_to(root)), **item(p)) for k, p in paths.items()},
                         counts=counts, support_IoU=counts['common']/(counts['mask']+counts['non_saturated']-counts['common']),
                         mask_intermediate=int(((mask != 0) & (mask != 255)).sum()),
                         depth_min=int(depth.min()), non_saturated_code_max=int(depth[nonsaturated].max())))
        # Diagnostic model only. Compare depth-code monotonic affine relationships against
        # a centered sphere inferred from apparent depth support on fitting views.
        if i in fitting:
            yy, xx = np.where(common[::16, ::16])
            xx, yy = 16 * xx, 16 * yy
            local = np.stack(((xx - 540) / focal, -(yy - 540) / focal, -np.ones_like(xx)), 1)
            unit = local / np.linalg.norm(local, axis=1, keepdims=True)
            o = pose[:3, 3] / 2
            d = unit @ pose[:3, :3].T
            pixel_radius = np.sqrt(counts['non_saturated'] / np.pi)
            distance = np.linalg.norm(o)
            radius = distance * pixel_radius / np.hypot(focal, pixel_radius)
            near = -d @ o
            disc = near**2 - distance**2 + radius**2
            keep = disc > .01
            x = near[keep] - np.sqrt(disc[keep])
            design['ray_distance'].append(x)
            design['axial'].append(-x * unit[keep, 2])
            observed.append(depth[yy[keep], xx[keep]])
    y = np.concatenate(observed)
    witness = {}
    for name, groups in design.items():
        x = np.concatenate(groups)
        slope, offset = np.linalg.lstsq(np.stack((x, np.ones_like(x)), 1), y, rcond=None)[0]
        witness[name] = dict(codes_per_normalized_unit=float(slope), offset_codes=float(offset),
                             rmse_codes=float(np.sqrt(np.mean((x*slope+offset-y)**2))), samples=len(x))
    return dict(status='reference_admission_held', root=str(root),
                train_transforms=item(path), nominal_test_transforms=item(test_path),
                nominal_test_frames=len(test['frames']), delivered_test_pngs=len(list((root/'test').glob('*.png'))),
                rgb_shape=shape, rgb_alpha='all 255', focal_pixels=float(focal), rotation_max_error=orthogonal,
                scaled_camera_radius=[float(np.linalg.norm(origins, axis=1).min()), float(np.linalg.norm(origins, axis=1).max())],
                transform='OpenGL c2w, integer grid with centered principal point as pinned G, translations /2',
                prospective_split=dict(fitting=fitting, validation=[5], evaluation=held),
                depth='grayscale 16-bit, 65535 treated as saturated/unknown support for this audit only',
                depth_encoding_witness=witness, views=rows,
                requirements=['Authenticate compositor mapping, depth units and clip/sentinel semantics',
                              'Independently verify geometric support and negative-label registration'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    write(args.output, audit(args.root))
