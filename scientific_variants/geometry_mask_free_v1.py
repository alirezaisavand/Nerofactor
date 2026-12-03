"""Remove explicit silhouette supervision from the pinned Bell G path."""
from contextlib import contextmanager
from unittest.mock import patch
import inspect
from textwrap import dedent

from infrastructure.signatures import require
from scientific_variants.geometry_tensor_ide_v1 import bind_method


def remove_span(fn, start, end):
    src = dedent(inspect.getsource(fn))
    require(src.count(start) == src.count(end) == 1 and src.index(start) < src.index(end),
            'Mask-free source anchors differ')
    # Keep the leading indentation on the line that follows the removed block.
    return src[src.index(start):src.index(end)]


def methods(renderer):
    original = renderer.NeROShapeRenderer
    build = renderer.build_imgs_info
    build = bind_method(build, [
        (remove_span(build, 'if is_nerf:\n        masks =', 'Ks = np.stack'), 'images = color_map_forward(images).astype(np.float32)\n\n    '),
        ("    imgs_info['masks'] = masks\n", ''),
    ])

    class MaskFree(original):
        pass

    construct = original._construct_ray_batch
    MaskFree._construct_ray_batch = bind_method(construct, [
        ("    if is_train:\n        masks = imgs_info['masks'].reshape(imn, h * w)\n", ''),
        ("    if is_train:\n        ray_batch['masks'] = masks.float().reshape(rn).to(device)\n", ''),
    ])
    step = original.train_step
    MaskFree.train_step = bind_method(step, [
        (remove_span(step, "masks_reshaped = ", 'return outputs'), ''),
    ])
    test = original.test_step
    MaskFree.test_step = bind_method(test, [
        ("    gt_depth, gt_mask = self.database.get_depth(target_img_ids[index])  # used in evaluation\n", ''),
        (remove_span(test, '        h, w = gt_depth.shape', '    ray_batch, input_poses'), ''),
        (remove_span(test, '    # used in evaluation\n', '    self.zero_grad()'), ''),
    ])
    return build, MaskFree


@contextmanager
def select(renderer, variant):
    original = renderer.NeROShapeRenderer
    require(renderer.name2renderer['shape'] is original, 'Unexpected G renderer dispatch')
    build, derivative = methods(renderer)
    derivative.geometry_variant = variant
    with patch.object(renderer, 'build_imgs_info', build), patch.dict(renderer.name2renderer, shape=derivative):
        yield derivative


def config(cfg):
    require(cfg['loss']==['nerf_render','eikonal','std','init_sdf_reg','occ','mask','curv','opacity'],
            'Frozen Bell objective differs')
    return dict(cfg, loss=[name for name in cfg['loss'] if name != 'mask'])
