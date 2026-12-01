import ast
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import cat_confirmation_gate18 as m
from experiments import cat_confirmation_render_gate18 as render
from experiments.analyze_cat_confirmation_gate18 import admitted_reference
from experiments.train_cat_confirmation_gate18 import trainer_source
from infrastructure.signatures import SignatureError


def test_bound_cat_asset_and_exact_derivation_without_camera_decode(monkeypatch):
    f=m.freeze(m.ROOT/m.FREEZE,m.digest(m.ROOT/m.FREEZE))
    paths=m.paths(f)
    def fail(*_):
        raise AssertionError('metadata path opened a camera calibration')
    monkeypatch.setattr(render,'calibrations',fail)
    inventory=m.ensure_inputs(f,paths)
    v,tri=m.geometry(f,paths['mesh'])
    assert v.shape==(530122,3) and tri.shape==(1060244,3)
    assert len(inventory['removed_exact_zero_area_face_ids'])==16
    assert sum(r['maximum_hits_under_IoU'] for r in inventory['selected'].values())==76170
    assert set(m.HELD).isdisjoint(m.SPLITS['fitting'])


def test_synthetic_pinhole_raster_and_foreground_ledger():
    pose=np.column_stack((np.eye(3),np.zeros(3))).astype(np.float32)
    k=np.array([[100,0,64],[0,109,64],[0,0,1]],dtype=np.float32)
    o,d=render.rays(pose,k,128,128)
    mask=np.zeros((128,128),bool)
    mask[22:70,43:88]=True
    mask=mask.ravel()
    a=dict(origins=o,directions=d,positions=o+d*2,raw_normals=d,normals=-d,
           depth=np.where(mask,2,10),hit=mask)
    out=render.geometry_checks(0,a,pose,k,mask,int(mask.sum()*10//9))
    assert out['hits']==mask.sum() and out['silhouette_iou']==1
    assert out['mesh_only']==out['historical_mask_only']==0
    with pytest.raises(SignatureError,match='geometry'):
        render.geometry_checks(0,dict(a,normals=d),pose,k,mask,int(mask.sum()*10//9))


@pytest.mark.parametrize('count',[1,3,4])
def test_shared_component_refinement_and_budget(count):
    ids=np.array([11,30,51,77])
    roles=tuple(f'field{i}' for i in range(count))

    def fetch(entries,grid,kind):
        pix=entries['pixels']
        components=np.full((len(pix),count,3,3),.01)
        if grid==m.BASE[0]:
            components[pix==51,-1,1]+=.02
        components[:,:,2]=components[:,:,0]+components[:,:,1]
        return dict(pixels=pix,grid=np.array(grid),components=components,
                    visibility=np.full(len(pix),grid**2,dtype=np.int64))

    result,refined,gates=render.solve(ids,fetch,roles,0,2)
    assert refined==[51] and all(g['passed'] for r in gates.values() for g in r.values())
    np.testing.assert_array_equal(result['grids'][:,2],m.HIGH)
    with pytest.raises(SignatureError):
        render.solve(ids,fetch,roles,0,0)


def test_matched_trainer_runtime_and_finalization_dispatch():
    for arm in m.ARMS:
        text=trainer_source(arm)
        compile(text,'cat-generated-trainer','exec')
        assert text.count('optimizer.step()')==1 and 'for step in range(10000)' in text
        assert 'preapproved_numeric_admission_passed' in text
        assert 'truth_light=acquisition.illumination_reference(directions)' in text
        assert 'acquisition.audit_illumination(directions,light,truth_light)' in text
        assert text.count('hetero.freeze(args.freeze,args.freeze_sha256)')==1
        assert 'O1_handoff_sha256' not in text
        tree=ast.parse(text)
        assert sum(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='load'
                   and isinstance(n.func.value,ast.Name) and n.func.value.id=='torch' for n in ast.walk(tree))==1


def test_conditional_admission_binds_same_reference_and_frozen_support(tmp_path):
    args=SimpleNamespace(commit='1'*40,freeze_sha256='2'*64,authorization_sha256='3'*64)
    common=dict(protocol=m.PROTOCOL,commit=args.commit,freeze_sha256=args.freeze_sha256,
                authorization_sha256=args.authorization_sha256)
    files={}
    for c in m.PANEL:
        name=f'view-{c}.npz'
        np.savez(tmp_path/name,pixel_indices=np.array([c]))
        files[name]=m.item(tmp_path/name)
    receipt=tmp_path/'receipt.json'
    backend={'variant':'fixture'}
    m.write(receipt,dict(common,status='complete',phase='reference',cleanup_verified=True,backend=backend,
        views={'L1':{str(c):{'points':1} for c in m.PANEL}},outputs=files,
        counters={'L1':{'maximum_reference_points':len(m.PANEL)}},optimizer_returns=0,checkpoint_loads=0))
    verification=tmp_path/'verification.json'
    m.write(verification,dict(common,status='verified_conditional_reference',zero_native_models=True,
        reference_receipt=m.item(receipt),support={'splits':m.SPLITS,'view_counts':[1]*len(m.PANEL)}))
    args.reference_verification_sha256=m.digest(verification)
    f=dict(splits=m.SPLITS,backend=backend)
    assert admitted_reference(f,args,tmp_path,verification)['support']['view_counts']==[1]*len(m.PANEL)
    np.savez(tmp_path/f'view-{m.PANEL[0]}.npz',pixel_indices=np.array([127]))
    with pytest.raises(SignatureError):
        admitted_reference(f,args,tmp_path,verification)
