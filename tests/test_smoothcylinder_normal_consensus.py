import numpy as np

from experiments import smoothcylinder_normal_consensus as p
from experiments import score_smoothcylinder_normal_consensus as score


def test_robust_consensus_rejects_observed_outliers_and_missing_view_spread():
    theta=np.linspace(-.7,.7,12)
    directions=np.stack((np.sin(theta),np.zeros(12),np.cos(theta)),axis=-1)
    vectors=np.tile([0.,0.,1.],(12,1))
    vectors[[0,5,11]]=[1.,0.,0.]
    keep=np.ones((1,12),bool)
    keep[0,6]=False  # This slot can never vote, regardless of its value.
    predictions=vectors[None]
    view=directions[None]
    axis,valid,donors,inliers,spread,confidence=p.fuse(predictions,view,keep,np.array([[0.,0.,1.]]))
    np.testing.assert_allclose(axis,[[0.,0.,1.]])
    assert valid.item() and donors.item()==11 and inliers.item()==8
    assert spread.item()>10 and 0<confidence.item()<1
    predictions[0,6]=[-1,0,0]
    np.testing.assert_array_equal(axis,p.fuse(predictions,view,keep,np.array([[0.,0.,1.]]))[0])
    fixed=np.repeat(view[:,6:7],12,axis=1)
    assert not p.fuse(predictions,fixed,keep,np.array([[0.,0.,1.]]))[1].item()


def test_projection_center_convention_and_raster():
    pose=np.column_stack((np.eye(3),np.zeros(3)))
    K=np.array([[1000.,0,540.],[0,1000.,540.],[0,0,1.]])
    selected=np.array([p.LATTICE[0,0],p.LATTICE[0,1],p.LATTICE[-1,-1]])
    _,directions=p.pair.primary(pose,K,selected)
    xy,inside=p.projection(2*directions,pose,K)
    y,x=np.divmod(selected,1080)
    np.testing.assert_allclose(xy,np.column_stack((x+.5,y+.5)),atol=1e-10)
    assert inside.all()


def test_low_coverage_cannot_admit_even_if_angles_are_perfect():
    good=dict(reference=100,consensus=dict(count=80,coverage=.8,median_p90_p95=[1,2,3]),
              raw_matched=dict(count=80,median_p90_p95=[10,20,30]),
              consensus_matched=dict(count=80,median_p90_p95=[1,2,3]))
    rows={str(i):{r:dict(good) for r in score.REGIONS} for i in range(12)}
    radial=[dict(reference=100,coverage=.9)]*3
    bins=[dict(eligible=12,passing=12)]
    assert score.readiness(rows,radial,bins)['passed']
    for i in range(3):
        rows[str(i)]['top_cap']['consensus']=dict(good['consensus'],coverage=.2)
    assert not score.readiness(rows,radial,bins)['passed']
