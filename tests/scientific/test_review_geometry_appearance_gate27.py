import numpy as np

from experiments.geometry_appearance_gate26 import stencil
from experiments.review_geometry_appearance_gate27 import held_scopes, paired_metrics


def test_diffuse_can_reverse_a_wrong_specular_descent_and_preserve_undefined():
    h=.002
    centers=[[0.,0.],[.06,.03],[.08,.04]]
    xy=np.concatenate([stencil(c,h) for c in centers])
    spec=np.zeros((2,len(xy),3))
    spec[:,:,0]=.08+.06*xy[:,0]
    predicted=spec.copy()
    predicted[0,:,0]=.02+.03*xy[:,0]
    predicted[1,:,0]=.08
    diffuse=np.zeros_like(spec)
    diffuse[:,:,1]=.2+2.*xy[:,1]
    metrics=paired_metrics(predicted,spec,diffuse,np.ones((2,3),bool),
        dict(difference_step=h,centers_rad=centers,gradient_min_norm=1e-7,jacobian_min_norm=1e-6))
    assert metrics['total']['wrong_descent']==0
    assert metrics['specular']['wrong_descent']==2
    assert metrics['specular']['undefined_cosines']==2
    assert metrics['matched']['total_right_specular_wrong']==2
    assert metrics['matched']['total_defined_only']==2


def test_pooled_support_preserves_the_all_held_cohort():
    widths=np.array([[.2,.5],[.2,.2],[.2,.5],[.3,.3]])
    held=dict(cohort=np.array(['all','orientation','orientation','view']),fields=widths)
    scopes=held_scopes(held)
    assert scopes['pooled'].sum()==4
    assert scopes['all'].sum()==1
    assert scopes['orientation_anisotropic'].sum()==1
    assert scopes['exact_isotropy'].sum()==2
