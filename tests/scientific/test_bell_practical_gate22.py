"""CPU fixtures for the new acquisition, data access and downstream support boundaries."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import bell_practical_gate22 as b
from experiments.bell_practical_gate22 import ImagesOnly, image_objective


def state(ids, rgb):
    x=np.zeros((2,len(ids),1,3,3))
    x[:,:,:,0,:]=rgb
    x[:,:,:,2,:]=rgb
    return dict(pixels=np.asarray(ids,dtype=np.int64),components=x)


def test_assembly_preserves_archived_linear_and_missing_foreground():
    hit=np.zeros(128**2,bool)
    hit[[1,15,900]]=True
    old=state([1,900],.024321)
    patch=state([15],.00021)
    rgb,png,gates=b.assemble(hit,old,patch)
    np.testing.assert_array_equal(rgb.reshape(-1,3)[old['pixels']],old['components'][1,:,0,2])
    np.testing.assert_array_equal(b.image_mask(png).ravel(),hit)
    assert all(x['passed'] for x in gates.values())
    for invalid in (state([],0),state([1],.2), state([15,15],.2)):
        with pytest.raises(ValueError): b.assemble(hit,old,invalid)


def test_geometry_based_support_keeps_black_target():
    hit=np.zeros(128**2,bool)
    hit[:2]=True
    normals=np.zeros((len(hit),3))
    normals[:2,2]=[1,-1]
    directions=np.tile([0.,0.,-1.],(len(hit),1))
    target=np.zeros((128,128,3))
    result=b.material_observations(hit,np.zeros_like(normals),normals,directions,target)
    assert result['pixel_indices'].tolist()==[0]
    assert result['linear_rgb'].tolist()==[[0.,0.,0.]]


def test_validation_has_no_depth_file_and_does_not_expose_placeholders():
    class Base:
        def __init__(self,name): pass
    class Database(Base):
        def get_depth(self,camera): raise AssertionError('truth read')
    db=SimpleNamespace(GlossySyntheticDatabase=Database,BaseDatabase=Base)
    class Shape:
        def test_step(self,index,step):
            return dict(gt_depth=None,gt_mask=None,ray_rgb=23)
    renderer=SimpleNamespace(build_imgs_info=lambda *a:None,NeROShapeRenderer=Shape,name2renderer={'shape':Shape})
    dataset=SimpleNamespace()
    a=ImagesOnly(Path('/inputs/training'),{},dict(train=['0'],validation=['58']))
    a.bind(db,renderer,dataset)
    scene=dataset.parse_database_name('syn/bell','/inputs/training')
    with a.visiting('validation'):
        assert not scene.get_depth('58')[1].any()
        with pytest.raises(ValueError):scene.get_depth('11')
    with image_objective(renderer,None) as shape:
        assert shape().test_step(0,999)==dict(ray_rgb=23)
    assert renderer.name2renderer['shape'] is Shape


def test_inherited_freeze_and_variant_dispatch():
    from contextlib import ExitStack
    from experiments.bell_practical_gate22 import bindings,lifecycle
    sha=b.geometry.digest(b.ROOT/b.FREEZE)
    f=b.plan(sha)
    args=SimpleNamespace(commit='fixture',freeze_sha256=sha,authorization_sha256='fixture')
    with ExitStack() as stack:
        bindings(stack,f,args)
        assert lifecycle.g.freeze(sha)['inventory']==f['inventory']
        assert lifecycle.context(f,args)['variant']==b.VARIANT
        assert lifecycle.g.authorization(f,'fixture',sha)['material_updates']==0
        with pytest.raises(ValueError):lifecycle.g.freeze('foreign')
