import ast
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import bell_geometry_tensor_gate19 as m
from experiments import analyze_bell_geometry_tensor_gate19 as analysis
from experiments import bell_geometry_tensor_gate19 as run
from experiments import bell_tensor_gate16_v2 as parent


def plan():
    path=m.ROOT/m.FREEZE
    return m.freeze(path,m.digest(path))


def test_freeze_inherits_training_and_matches_exact_target_inventory():
    f=plan()
    prior=m.original()
    for key in ('lights','initialization','tensor_admission','support','steps','policy','active_shader','construction_shader'):
        assert f[key]==prior[key]
    assert {a:f['arms'][a]['work'] for a in m.ARMS}=={
        a:prior['arms'][b]['work'] for a,b in m.CONTROLS.items()}
    assert f['reference_work']==m.g15.angular_work(24,24,1)
    assert f['held_work']['third']['BRDF_point_directions']==3*f['held_work']['third']['shadow_directions']
    code=run.trainer_source()
    ast.parse(code,feature_version=(3,8))
    marker='        coarse,reference=acquisition.compatibility_rgb(58,ix)'
    assert code.split(marker)[1].replace('rotated L2, Gate 19 O1-only FP64 validation probe',
        'rotated L2, archived Gate 15 FP64 reference')==parent.trainer_source().split(marker)[1]


def test_actual_O1_acquisition_separates_geometry_from_L1_targets(tmp_path, monkeypatch):
    f=plan(); p=m.paths(f)
    sha=m.digest(m.ROOT/m.FREEZE); commit='0'*40
    auth=tmp_path/'cpu-test-authorization.json'
    m.write(auth,m.authorization(f,commit,sha))
    args=SimpleNamespace(phase=m.ARMS[0],commit=commit,freeze_sha256=sha,
                         authorization=auth,authorization_sha256=m.digest(auth))
    monkeypatch.setitem(run.Acquisition.runtime.__globals__,'validate_runtime',lambda paths: None)
    statvfs=os.statvfs
    monkeypatch.setattr(os,'statvfs',lambda path: SimpleNamespace(f_flag=os.ST_RDONLY)
                        if Path(path)==p['oracle'] else statvfs(path))
    original_geometry=run.Acquisition.geometry
    views={}

    class ReachedGeometry(Exception):
        pass

    def stop(a,setup,path):
        vertex,faces=m.g13.g.mesh_arrays(p['O1']/'candidate.ply')
        geometry,_,meta=original_geometry(a,setup,path)
        np.testing.assert_array_equal(geometry['vertices_native'],vertex)
        np.testing.assert_array_equal(geometry['triangles'],faces)
        assert meta['O1']==m.item(p['O1']/'candidate.ply')
        assert a.freeze(m.ROOT/m.FREEZE,sha)==f
        assert setup['tensor_training']['representation']==f['arms'][args.phase]['representation']
        views.update(a.dataset(setup,p['oracle'],p['admission'],p['verification'])[1])
        raise ReachedGeometry

    monkeypatch.setattr(run.Acquisition,'geometry',stop)
    with pytest.raises(ReachedGeometry):
        run.train(f,args,p)
    assert not args.output.exists()
    o1=views[58]
    oracle,_=m.view(p,58,'oracle')
    np.testing.assert_array_equal(o1['pixel_indices'],oracle['pixel_indices'])
    np.testing.assert_array_equal(o1['outgoing'],oracle['outgoing'])
    assert (o1['position']!=oracle['position']).any()
    ref=p['prior']/'references/camera-58.npz'
    np.testing.assert_array_equal(o1['linear_components'],m.numeric(ref)['components'][1,:,0])
    pool=m.g13.fit_pool(views)
    assert set(pool)=={'position','normals','outgoing','linear_components'}
    assert len(pool['position'])==483062
    np.testing.assert_array_equal(pool['position'][:len(views[m.g13.panel()[0]]['position'])],
                                  views[m.g13.panel()[0]]['position'])


def test_reference_and_held_replay_preserve_counts_and_roles():
    f=plan();p=m.paths(f)
    inventory=m.read(m.ROOT/m.g13.INVENTORY)['files']['gate12']

    def fetch(light,c,view,roles,ids,n,suffix):
        size=len(ids['pixels'])
        if c==58:
            visibility=np.full(size,n*n,np.int64)
        else:
            old=p['gate12']/f'{c}-O1-base-{n}.npz'
            saved=m.numeric(m.check(old,inventory[old.name]))
            ix=np.searchsorted(saved['pixels'],ids['pixels'])
            np.testing.assert_array_equal(saved['pixels'][ix],ids['pixels'])
            visibility=saved['visibility'][ix,0].astype(np.int64)
        channels=np.ones((size,len(roles),3,3),np.float64)
        channels[:,:,2]=2
        return dict(pixels=ids['pixels'],components=channels,visibility=visibility,grid=np.array(n))

    for phase in ('reference','held'):
        for key,views,work in run.solve(f,p,phase,fetch):
            roles,_,limits,_=run.cases(f,p,phase)
            count=sum(row['points'] for state,row in views.values())
            assert count==(24 if phase=='reference' else 19516)
            assert work==m.g15.angular_work(count,0,len(roles[key]))
            assert all(work[k]<=v for k,v in limits[key].items())


def test_factorial_scoring_keeps_undefined_raster_out_of_denominator():
    archive=dict(coverage_oracle_hit=np.array([1,1,1,0,0],bool),
                 coverage_O1_hit=np.array([1,1,0,1,0],bool),
                 coverage_positive_pool=np.array([1,1,0,0,0],bool))
    c=analysis.support(archive)
    assert c['jointly_known']==3 and c['missing_O1']==c['excess_O1']==1
    assert c['undefined_O1']==c['undefined_Oracle']==1
    roles={'true-Oracle':.1,'true-O1':.3,analysis.CHART:.2,analysis.AMBIENT:.15,
           analysis.CHART_O1:.4,analysis.AMBIENT_O1:.5}
    values={}
    for name,value in roles.items():
        a=np.full((2,2,3,3),value)
        a[:,:,2]=2*value
        values[name]=a
    result=analysis.score(values,{'all':np.ones(2,bool)},c)
    geom=result['contrasts']['O1_true-minus-Oracle_true']
    assert geom['raster_denominator']==3 and not geom['full_raster_defined']
    np.testing.assert_allclose(geom['all']['RGB']['rmse'],.4)
    np.testing.assert_allclose(geom['raster_known_support']['RGB'],.4*np.sqrt(2/3))
    np.testing.assert_allclose(result['joint_error_scalar_differences']['within_geometry_RGB_RMSE_interaction'],.3)
