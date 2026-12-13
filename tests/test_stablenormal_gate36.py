"""Gate 36 CPU checks using analytic geometry and already saved calibration arrays."""
from pathlib import Path

import numpy as np
import pytest

from experiments import analyze_stablenormal_gate36 as score
from experiments import stablenormal_gate36 as g
from infrastructure.signatures import SignatureError


def camera():
    # Nontrivial rotation and translation keep the point and vector maps distinct.
    return np.array([[0.,0.,1.,.4],[0.,1.,0.,-.2],[-1.,0.,0.,3.]])


def test_signed_handed_axes_and_inverse_camera_rotation():
    p = camera()
    inv = -np.eye(3)@p[:,:3]
    assert np.linalg.det(inv)==pytest.approx(-1)
    axes,valid = g.model_to_world(np.eye(3),p)
    np.testing.assert_allclose(axes@p[:,:3].T,-np.eye(3))
    assert valid.all()
    # A camera-facing analytic plane is positive model Z, negative optical Z.
    norm,_ = g.model_to_world([[0.,0.,1.]],p)
    assert (norm@p[:,:3].T)[0,2]==-1.
    assert g.angle(norm,-norm)[0]==pytest.approx(180.)
    wrong = p.copy()
    wrong[0,:3] *= -1
    with pytest.raises(SignatureError,match='Improper'):
        g.model_to_world(np.eye(3),wrong)


def test_unit_validity_and_signed_angles():
    n,ok = g.unit([[3.,4.,0.],[0.,0.,0.],[np.nan,0.,1.],[0.,1.,np.inf]])
    assert ok.tolist()==[True,False,False,False]
    np.testing.assert_allclose(n[0],[.6,.8,0.])
    np.testing.assert_array_equal(n[1:],0)
    assert g.angle(n[:1],n[:1])[0]<1e-5
    assert g.angle(n[:1],np.array([[0.,0.,1.]]))[0]==pytest.approx(90.)
    assert g.angles(np.empty(0),3)['median_p90_p95'] is None


def test_projection_returns_pixel_centers_for_rotated_pose_and_resized_intrinsics():
    p = camera()
    k = np.array([[180.,0.,9.],[0.,220.,6.],[0.,0.,1.]])
    o,d = g.rays(p,k,12,18)
    expected = np.column_stack((np.tile(np.arange(18)+.5,12),np.repeat(np.arange(12)+.5,18)))
    xy,visible = g.project(o+d*2,p,k)
    assert visible.all()
    np.testing.assert_allclose(xy,expected,atol=1e-13)
    scale = np.diag([2.,.5,1.])
    new,visible = g.project(o+d*2,p,scale@k)
    np.testing.assert_allclose(new,expected*[2.,.5],atol=1e-13)
    _,behind = g.project(o-d,p,k)
    assert not behind.any()


def test_bilinear_rejects_out_of_frame_and_invalid_neighbors():
    f = np.broadcast_to([0.,0.,-1.],(4,5,3)).copy()
    v = np.ones((4,5),bool)
    v[0,0]=False
    n,ok = g.bilinear(f,v,np.array([[1.5,1.5],[.7,.7],[4.5,1.5],[-.1,1.5]]))
    assert ok.tolist()==[True,False,False,False]
    np.testing.assert_array_equal(n[0],[0.,0.,-1.])


def test_cross_view_exact_los_excludes_occlusion(monkeypatch):
    pose = np.c_[np.eye(3),np.zeros(3)]
    k = np.array([[4.,0.,2.],[0.,4.,2.],[0.,0.,1.]])
    xyz = np.array([[0.,0.,2.],[.3,.2,2.],[-.2,.1,2.]])
    source = dict(anchors=dict(xyz=xyz,normal=np.array([[0.,0.,-1.],[0.,0.,-1.],[0.,0.,1.]])))
    def cast(mesh,rays):
        assert len(rays)==2 and np.allclose(np.linalg.norm(rays[:,3:],axis=1),1.)
        return np.array([2.,1.5]),None
    monkeypatch.setattr(score,'visible',cast)
    xy,vis,stats = score.mutual_visibility(dict(size=(4,4)),source,dict(pose=pose,K=k),None)
    assert stats==dict(sampled=3,projected_front=2,support_visible=1)
    assert vis.tolist()==[True,False,False]
    a = dict(norm=np.tile([0.,0.,-1.],(3,1)),support=np.ones(3,bool))
    b = dict(norm=np.broadcast_to([0.,0.,1.],(4,4,3)),support=np.ones((4,4),bool))
    values,metric = score.compare_visible(xy,vis,a,b)
    assert len(values)==metric['count']==metric['opposed']==1
    assert values[0]==pytest.approx(180.)


def test_bell_saved_pixel_arithmetic_and_fixed_fitting_lighting_pairs():
    f = g.plan(g.digest(g.ROOT/g.FREEZE))
    assert not Path(f['output']).exists()
    assert len(tuple(g.keys(f)))==30
    assert len(f['bear']['views'])==len(f['bell']['views'])==10
    for name in ('bear','bell'):
        rows = score.calibration(f[name],name)
        for v in f[name]['views']:
            c = v['camera']
            pose,k = rows[c]
            if name=='bell':
                assert str(c) in f[name]['fitting_split']
                geom = score.geometry(f[name],v,pose,k,{},name)  # Saved arrays only.
                assert geom['hit'].sum()==v['foreground_pixels']
                assert 0 < geom['use'].sum() <= geom['hit'].sum()
                assert set(v['rgb'])=={'L0','L1'}
            else:
                assert (v['name'],c) in map(tuple,f[name]['fitting_split'])
                assert g.rgb_image(v['rgb']['Photo']).size==(768,1024)
