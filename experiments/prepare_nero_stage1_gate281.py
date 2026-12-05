"""File-only Bell L1 admission and acquisition binding for official NeRO Stage I."""
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import numpy as np

from benchmarks.bell_geometry_gate10_v1 import calibration_sha
from experiments.bell_geometry_gate10_train_v1 import Acquisition
from infrastructure.signatures import require
from scientific_variants.geometry_tensor_ide_v1 import bind_method

def identity(path):
    return dict(bytes=path.stat().st_size, sha256=sha256(path.read_bytes()).hexdigest())


def validate_split(split):
    train, validation, held = (split[k] for k in ('train','validation','held_view_nvs'))
    all_ids = train+validation+held
    require(len(train)==122 and validation==['58'] and set(held)=={'11','105','114','17','76'}
            and len(all_ids)==128 and set(all_ids)==set(map(str,range(128))),
            'Unexpected Gate 22 Bell L1 camera split')
    return train+validation


def rgb_inventory(split, archived_manifest, calibration):
    ids = validate_split(split)
    wanted = [f'bell/{c}.png' for c in ids]
    require(set(wanted) <= set(archived_manifest), 'Missing admitted Gate 22 RGB file')
    # Gate 22 records RGB and masks in staged.json. Its numeric calibration
    # is admitted separately by the canonical array digest.
    return {**{f:archived_manifest[f] for f in wanted},'calibrations.npz':identity(calibration)}


def validate_rgb_root(root, manifest, split, expected_calibration_sha):
    ids=validate_split(split)
    require(set(manifest)=={'calibrations.npz',*(f'bell/{c}.png' for c in ids)},
            'NeRO manifest includes an unexpected view or channel')
    require(not any(p.is_symlink() for p in root.rglob('*')), 'Unexpected symlink in NeRO RGB mount')
    require(set(manifest)=={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()},
            'NeRO RGB mount contains files outside the fixed inventory')
    for name,value in manifest.items():
        require(identity(root/name)==value, 'NeRO acquisition bytes differ: '+name)
    with np.load(root/'calibrations.npz',allow_pickle=False) as data:
        require(set(data.files)=={'source_camera_ids','pose','K'}, 'Unexpected Bell calibration payload')
        a={k:data[k] for k in data.files}
    require(a['pose'].shape==(123,3,4) and a['K'].shape==(123,3,3)
            and a['K'].dtype==a['pose'].dtype==np.float32 and a['source_camera_ids'].dtype==np.int64
            and np.array_equal(a['source_camera_ids'],np.array(ids,dtype=np.int64))
            and calibration_sha(a)==expected_calibration_sha,'NeRO training calibration differs')
    return {c:(a['pose'][i],a['K'][i]) for i,c in enumerate(ids)}


def stage_rgb_only(source, destination, manifest, split, expected_calibration_sha):
    """Copy only verified RGB and numeric calibration bytes to a fresh root."""
    require(not destination.exists(), 'NeRO RGB output must be fresh')
    require(manifest==rgb_inventory(split,manifest,source/'calibrations.npz'),
            'NeRO source manifest is not RGB only')
    require(all(identity(source/name)==value for name,value in manifest.items()),
            'NeRO source RGB/calibration differs')
    (destination/'bell').mkdir(parents=True,exist_ok=False)
    for name in manifest:
        copyfile(source/name,destination/name)
    return validate_rgb_root(destination,manifest,split,expected_calibration_sha)


def validation_rgb_only(original):
    """Remove exactly the unused oracle depth outputs in official test_step."""
    return bind_method(original, [
        ('target_imgs_info, target_img_ids = self.test_imgs_info, self.test_ids',
         'target_imgs_info = self.test_imgs_info'),
        ('    gt_depth, gt_mask = self.database.get_depth(target_img_ids[index])  # used in evaluation\n',''),
        ('        h, w = gt_depth.shape\n'
         "        dh, dw = int(self.cfg['downsample_ratio'] * h), int(self.cfg['downsample_ratio'] * w)\n"
         '        gt_depth, gt_mask = cv2.resize(gt_depth, (dw, dh), interpolation=cv2.INTER_NEAREST), \\\n'
         '            cv2.resize(gt_mask.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST)\n'
         '    gt_depth, gt_mask = torch.from_numpy(gt_depth), torch.from_numpy(gt_mask.astype(np.int32))\n',''),
        ("    # used in evaluation\n"
         "    outputs['gt_depth'] = gt_depth.unsqueeze(-1)\n"
         "    outputs['gt_mask'] = gt_mask.unsqueeze(-1)\n",''),
    ])


@contextmanager
def bind_acquisition(database, renderer, train_dataset, root, cameras, split):
    """Use only inside a separately approved process with official imports."""
    validate_split(split)
    acquisition=Acquisition(root,cameras,split)
    original=renderer.NeROShapeRenderer.test_step
    validation=validation_rgb_only(original)
    with ExitStack() as stack:
        for mod in (renderer,train_dataset):
            for name in ('parse_database_name','get_database_split'):
                stack.enter_context(patch.object(mod,name,getattr(mod,name)))
        stack.enter_context(patch.object(renderer,'build_imgs_info',renderer.build_imgs_info))
        stack.enter_context(patch.object(renderer.NeROShapeRenderer,'test_step',validation))
        acquisition.bind(database,renderer,train_dataset)
        yield acquisition


def audit_validation_binding(source):
    """Compile the official validation definition without importing its model."""
    from scientific_variants.geometry_appearance_gate27 import source_definitions
    method_file=source/'network/renderer.py'
    methods=source_definitions(method_file,{'NeROShapeRenderer'},dict(nn=type('Namespace',(),{'Module':object})))
    original=methods.NeROShapeRenderer.test_step
    bound=validation_rgb_only(original)
    verify_names={'imgs_info_downsample','compute_rgb_loss','render'}
    require(verify_names<=set(bound.__code__.co_names)
            and 'get_depth' not in bound.__code__.co_names
            and 'gt_depth' not in bound.__code__.co_consts
            and 'gt_mask' not in bound.__code__.co_consts,'Upstream NeRO validation adapter differs')
    return dict(test_step_original_reads_depth='get_depth' in original.__code__.co_names,
                test_step_adapted_uses_depth=False,
                retained_outputs=['native RGB','predicted depth and normals','original downsampling','original PSNR selection'])
