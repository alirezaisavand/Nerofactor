from pathlib import Path

import numpy as np
import pytest

from benchmarks import cat_confirmation_gate18_v2 as m
from experiments import cat_confirmation_gate18_v2 as adapter
from infrastructure.signatures import SignatureError


def test_failed_raster_replays_with_archived_depth_and_no_ray_query():
    audit=m.read(m.ROOT/m.AUDIT)
    old=m.v1.freeze(m.ROOT/m.v1.FREEZE,m.V1_SHA)
    p=dict(m.v1.paths(old),failed_v1=Path(audit['v1_output']))
    pose,k=adapter.calibration(p)
    charged=[]
    ray=adapter.capture_ray(None,None,pose[0],k[0],p,0,lambda *values:charged.append(values))
    assert charged==[('reused_primary_rays',128**2)]
    d=m.depth_mask(0,p)
    ray['historical_mask']=adapter.native.source_mask(0,p)
    ray['depth_foreground_mask']=d
    limit=audit['panel']['0']['maximum_hits_under_depth_IoU']
    g=adapter.geometry_checks(0,ray,pose[0],k[0],d,limit)
    assert g['passed'] and g['hits']==5033 and g['depth_only']==14 and g['mesh_only']==6
    np.testing.assert_allclose(g['silhouette_iou'],.9960372498513969,atol=1e-15,rtol=0)
    assert g['historical_mask_only']==0 and g['mesh_only_vs_historical_mask']==1503
    with pytest.raises(SignatureError,match='silhouette gate failed'):
        adapter.geometry_checks(0,ray,pose[0],k[0],ray['historical_mask'],limit)
    adapter.check_saved_geometry(p['failed_v1']/'reference',ray,p,0)


def test_dispatch_freeze_and_original_science_identity():
    path=m.ROOT/m.FREEZE
    f=m.freeze(path,m.digest(path))
    old=m.v1.freeze(m.ROOT/m.v1.FREEZE,m.V1_SHA)
    assert all(f[k]==old[k] for k in ('panel','splits','lights','field','brdf','convergence','original_geometry_tolerances',
                                      'resources','base_initial','active_shader','policy','steps'))
    for a in m.ARMS:
        assert f['arms'][a]['trainer_sha256']==old['arms'][a]['trainer_sha256']
    run=adapter.rendering()
    replay=adapter.verify_render()
    assert run.__globals__['build_views'].__globals__['capture_ray'] is adapter.capture_ray
    assert replay.__globals__['check_saved_geometry'] is adapter.check_saved_geometry
    assert adapter.Acquisition.freeze is m.freeze
    assert f['reference_work']['primary_rays']+f['reference_work']['reused_primary_rays']==old['reference_work']['primary_rays']
    assert f['camera_numeric_decodes']==0
    assert m.ensure_inputs(f,m.paths(f))['selected']['0']['maximum_hits_under_IoU']>=5033
