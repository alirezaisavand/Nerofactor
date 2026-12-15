"""Focused CPU checks for the Sphere seed, compact observer and prospective endpoints."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh

from benchmarks import sphere_nero_baseline as b
from benchmarks.bell_geometry_gate102 import topology
from experiments import sphere_nero as adapter
from experiments import sphere_replication_metrics as geo
from experiments.score_sphere_nero import dent_summary, pixel_metrics, primary_decision


def test_seed_and_compact(tmp):
    cfg=dict(loss=adapter.parent.LOSSES,total_step=300000,optimizer_type='adam',
             lr_type='warm_up_cos',database_name='syn/bell',
             train_dataset_cfg=dict(database_name='syn/bell'),
             val_set_list=[dict(cfg=dict(database_name='syn/bell'))])
    assert adapter.configuration(cfg,'N-I',6034)['random_seed']==6034
    values={'psnr':np.array([28.5]),'ssim':np.array([.9]),'loss_eikonal':np.full(1000000,.25)}
    adapter.record_validation(tmp,5000,values,28.5)
    path=tmp/'validation.jsonl'
    assert path.stat().st_size<1024
    row=json.loads(path.read_text())
    assert row['metrics']['loss_eikonal']=={'count':1000000,'mean':.25}
    trainer=adapter.trainer()
    assert 'configuration' in trainer.__code__.co_names
    p=b.proposal()
    assert p['seed']==6034 and p['scalar_ide_features']==72
    assert p['arms']['N-I']['rgb_root'].endswith('/training/A')
    assert p['arms']['N-A']['rgb_root'].endswith('/training/I')


def test_bounds_and_orientation():
    mesh=trimesh.creation.icosphere(subdivisions=2,radius=.40)
    v=np.asarray(mesh.vertices)
    faces=np.asarray(mesh.faces)
    closed=topology(v,faces)[0]
    s=geo.shell(v,faces,closed,2e-6)
    assert s['encloses_origin']
    assert np.isclose(s['winding_about_origin'],1.)
    inward=geo.shell(v,faces[:,::-1],closed,2e-6)
    assert inward['encloses_origin'] and np.isclose(inward['winding_about_origin'],-1.)
    assert geo.distance_range(s,s,v[0],2e-6)[0]<.2
    open_faces=faces[:-1]
    other=geo.shell(v,open_faces,topology(v,open_faces)[0],2e-6)
    limit,method=geo.distance_range(s,other,v[open_faces[0,0]],2e-6)
    assert not other['encloses_origin'] and method=='target_vertex' and limit>=.8
    pts=np.array([[.2,0,.5],[0,-.2,1.],[0,0,0]],dtype=float)
    nearest,expected,_=trimesh.proximity.closest_point_naive(mesh,pts)
    result=geo.distance_probe(pts,expected,v,faces,3,2e-6)
    assert result['triangle_tests']==3*len(faces) and result['maximum_absolute_difference']<2e-6
    coords=np.linspace(-1,1,64,dtype=np.float32)
    grid=np.sqrt(coords[:,None,None]**2+coords[None,:,None]**2+coords[None,None,:]**2)-.4
    p=dict(orientation_offset=.004,orientation_sdf_deadband=1e-6,min_orientation_area_fraction=.9)
    labels=np.zeros(len(faces),dtype=int)
    out,_=geo.outward_signs(v,faces,labels,grid,p)
    inv,inv_record=geo.outward_signs(v,faces[:,::-1],labels,grid,p)
    ambiguity,_=geo.outward_signs(v,faces,labels,np.zeros_like(grid),p)
    assert (out==1).all() and (inv==-1).all() and (ambiguity==0).all()
    assert inv_record['component_negative_area_fraction']==[1.0]
    ref=(np.array([1.,1.]),np.array([[0,0,1.],[0,0,1.]]),np.array([0,1]))
    candidate=(np.array([1.,1.]),-ref[1],ref[2])
    scored=pixel_metrics(ref,candidate,np.ones(2),np.array([-1,0]))
    assert scored['IoU']==1 and scored['signed_normal_angle']['mean']==0 and scored['undefined_normal']==1


def test_decision():
    def endpoints(e, count, visible_lower):
        direction=dict(mean=e,max=e,std=.003)
        geom=dict(E=e,predicted_to_reference=direction,reference_to_predicted=direction)
        dent=dict(extent=dict(all=dict(count=count,support=262144)),
                  lower_fitting_visible_dent_count=visible_lower)
        return dict(empty=False,passes=[dict(whole=geom)]*2,cameras={},support=dict(held=dict(IoU=1-e)),
            distance_ranges=dict(predicted_to_reference=[.075,'enclosed_radial_shell'],
                                 reference_to_predicted=[.075,'enclosed_radial_shell']),
            inward_deformation=dent)
    policy=dict(surface_samples=262144,sampling_family_alpha=.01,relative_penalty=.2,uncertainty_multiplier=3,
                repeat_difference_multiplier=1.,replication=dict(global_family_alpha=.005,local_family_alpha=.005,
                                                                 distance_tolerance=2e-6,area_margin=.005))
    roles=dict(isotropic='N-I',anisotropic='N-A')
    rows={'N-I-300000-shared':endpoints(.0003,0,0),'N-A-300000-shared':endpoints(.000475,3000,2800)}
    ok=primary_decision(rows,roles,policy,1.48,.0002)
    assert ok['delta']>.00017 and ok['epsilon_E']<.00005 and ok['localized']['passed']
    assert ok['outcome']=='penalty_screen_positive' and ok['teacher_fitting_supported']
    rows['N-A-300000-shared']=endpoints(.000305,3000,2800)
    local_only=primary_decision(rows,roles,policy,1.48,.0002)
    assert local_only['outcome']=='penalty_screen_inconclusive' and local_only['teacher_fitting_supported']
    rows['N-A-300000-shared']['inward_deformation']['lower_fitting_visible_dent_count']=0
    unsupported=primary_decision(rows,roles,policy,1.48,.0002)
    assert not unsupported['teacher_fitting_supported']
    assert dent_summary(np.array([[0.,0.,-.25],[0.,0.,.4]]),.4,np.array([True,False]),1.,.01)[
        'lower_fitting_visible_dent_count']==1


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        test_seed_and_compact(Path(tmp))
    test_bounds_and_orientation()
    test_decision()
    print('PASS: replication seed and roles, compact log, shell/fallback, SDF normals, FP64 probe, decision rules.')
