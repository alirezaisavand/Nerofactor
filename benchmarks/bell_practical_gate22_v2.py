"""Remaining acquisition and prospective linear-image support."""
from benchmarks.bell_practical_gate22 import *
from benchmarks import bell_practical_gate22 as previous

FREEZE = 'docs/protocols/BELL_PRACTICAL_GATE22_V2.freeze.json'
PROTOCOL = 'bell-practical-l1-gate22-v2'


def linear_mask(rgb):
    require(rgb.shape==(128,128,3) and rgb.dtype.kind=='f' and
            np.isfinite(rgb).all() and (rgb>=0).all(), 'Invalid delivered linear raster')
    return (rgb>0).any(axis=-1)


def mask_diagnostics(rgb, png, truth):
    masks=dict(srgb=image_mask(png).ravel(),linear=linear_mask(rgb).ravel())
    require(truth.shape==(128**2,) and truth.dtype==bool,'Invalid isolated support truth')
    result={}
    for name,mask in masks.items():
        tp,fp,fn=int((mask&truth).sum()),int((mask&~truth).sum()),int((~mask&truth).sum())
        result[name]=dict(support=int(mask.sum()),tp=tp,fp=fp,fn=fn,mismatches=fp+fn,
            precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),iou=tp/max(tp+fp+fn,1))
    result.update(positive_lost_through_quantization=int((masks['linear']&~masks['srgb']).sum()),
                  exact_black_foreground=int((truth&~masks['linear']).sum()),
                  linear_sufficient=np.array_equal(masks['linear'],truth))
    return result


def plan(sha):
    require(geometry.digest(ROOT/FREEZE)==sha,'Gate 22 v2 freeze differs')
    new=read(ROOT/FREEZE)
    for name,identity in new['sources'].items():
        check(ROOT/name,identity)
    old=previous.plan(new['original_freeze_sha256'])
    return dict(old,**{**new,'objective':dict(old['objective'],mask_semantics='any strictly positive linear RGB channel')})


def authorization(f,commit,sha):
    return dict(approved=True,protocol=PROTOCOL,commit=commit,freeze_sha256=sha,host_output=f['host_output'],
        image=f['image'],variant=VARIANT,phases=['acquisition','stage','conditional-train','evaluate','verify'],
        launches=1,geometry_updates=300000,own_cpu_checkpoint_loads=5,material_updates=0,retries=0,
        new_foreground_observations=8275,reused_cameras=list(range(10)))
