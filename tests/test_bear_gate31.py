"""Focused file-only tests. No native models, scientific rendering or checkpoints."""
import ast
from pathlib import Path

import numpy as np
import pytest

from benchmarks.bear_gate31 import receiving_rays, surface_scores
from experiments.analyze_bear_gate31 import photo_stats, pool_photo
from experiments.bear_gate31_adapters import geometry_train, material_train
from experiments.bear_gate31_native import support_only
from experiments.prepare_bear_gate31 import ImageAcquisition, inventory, load_calibration
from infrastructure.signatures import SignatureError


def test_positive_facing_inventory_ignores_alpha():
    photo=np.array([[[128,30,4],[5,2,9],[0,201,255],[0,0,0]]],dtype=np.uint8)
    n=np.array([[0,0,1],[0,0,-1],[0,0,1],[0,0,0]],dtype=np.float32)
    outgoing=np.tile([0,0,-1.],(4,1))
    z=receiving_rays(photo,np.zeros((4,3)),n,-outgoing,np.array([1,1,1,10]))
    np.testing.assert_array_equal(z['pixel_indices'],[0,1,2])
    np.testing.assert_array_equal(z['shader_valid'],[True,False,True])
    counts=support_only(z,np.array([[True,True,False,True]]))
    assert counts['excess_positive']==counts['nonpositive']==counts['missing_photo_foreground']==1
    assert counts['fitting_rows']==2
    assert z['linear_rgb'][2,1]>.5


def test_role_bound_camera_adapter(tmp_path):
    fit=[['fit.jpg',2]]
    val=[['val.jpg',49]]
    split=dict(train=fit,validation=val,held_view_nvs=[['held.jpg',5]])
    for role,rows in [('train',fit),('validation',val)]:
        (tmp_path/role).mkdir()
        np.savez_compressed(tmp_path/role/'calibration.npz', camera_ids=[rows[0][1]],
                            filenames=[rows[0][0]],pose=np.eye(4)[None,:3],K=np.eye(3)[None])
    members=load_calibration(tmp_path,('train','validation'),split)
    acquisition=ImageAcquisition(tmp_path,members,split)
    assert 'held_view_nvs/calibration.npz' not in inventory(('train','validation'),split)
    with pytest.raises(SignatureError):
        acquisition.access('K','fit.jpg')
    with acquisition.visiting('train'):
        assert acquisition.access('pose','fit.jpg')==tmp_path/'train'
        for path in ('val.jpg','held.jpg'):
            with pytest.raises(SignatureError):
                acquisition.access('pose',path)
        with pytest.raises(SignatureError):
            acquisition.access('depth','fit.jpg')
    with pytest.raises(SignatureError):
        with acquisition.visiting('held_view_nvs'):
            pass


def test_appearance_scopes_and_weighted_pooling():
    a=np.zeros((24,24,3))
    p=a.copy();p[:12]=.2
    alpha=np.ones(a.shape[:2],bool)
    own=alpha.copy();own[20:]=False
    r=photo_stats(p,a,p,a,alpha,own,own)
    s=photo_stats(a,a,a,a,alpha,alpha,alpha)
    metrics=pool_photo([r,s])
    assert r['support']['missing']==96
    assert r['scopes']['common_valid']['SSIM_window_centers']==140
    assert s['scopes']['full_raster']['SSIM']==1.
    np.testing.assert_allclose(metrics['full_raster']['linear_RMSE'],.1)
    assert surface_scores([0,.011],[.005,.02])['thresholds'][1]['F']==.5


def test_native_sources_compile_and_launcher_separates_inputs():
    for fn in (geometry_train,material_train):
        ast.parse(fn(),feature_version=(3,8))
    launcher=(Path(__file__).resolve().parents[1]/'experiments/run_bear_gate31.sh').read_text()
    mount=launcher.split('launch material ',1)[1].split('fi',1)[0]
    assert set(x.split('dst=')[1].split(',')[0] for x in mount.splitlines() if 'dst=' in x)=={
        '/inputs/receiving','/inputs/initial/base.json','/inputs/initial/ambient.json','/inputs/admission'}
    assert 'dst=/outputs' in launcher and 'src=$out/$phase,dst=/outputs' in launcher
    assert launcher.index('stage-held "${args[@]}"')>launcher.index('launch material ')


def test_reversed_face_winding_uses_fixed_candidate_sign(tmp_path):
    from experiments.analyze_bear_gate31 import metric_scene,signed_visible_normals,visible
    pytest.importorskip('open3d')
    template=('ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\n'
              'property float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n'
              '0 0 0\n1 0 0\n0 1 0\n3 {}\n')
    paths=[tmp_path/'reference.ply',tmp_path/'candidate.ply']
    for path,indices in zip(paths,('0 1 2','0 2 1')):
        path.write_text(template.format(indices))
    ray=np.array([[.2,.2,1,0,0,-1],[2,2,1,0,0,-1]])
    (dr,nr),(dc,nc)=[visible(metric_scene(p)[0],ray) for p in paths]
    np.testing.assert_array_equal(nr[0],-nc[0])
    sn,pn,angles,excluded=signed_visible_normals(nr,nc,ray[:,3:],np.isfinite(dr),np.isfinite(dc))
    np.testing.assert_array_equal(pn,sn)
    np.testing.assert_array_equal(angles,[0.])
    assert excluded==0
    _,_,unflipped,_=signed_visible_normals(nr,nr,ray[:,3:],np.isfinite(dr),np.isfinite(dc))
    np.testing.assert_array_equal(unflipped,[180.])
