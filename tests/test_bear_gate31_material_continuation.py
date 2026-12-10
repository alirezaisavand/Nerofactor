"""CPU regressions at the actual compatibility, observation and restoration boundaries."""
from contextlib import nullcontext
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from benchmarks.bell_nero_gate29 import item, write
from experiments import bear_gate31_native as native
from experiments.bear_gate31_material_continuation import FREEZE, ROOT, authorization, plan
from infrastructure.signatures import SignatureError
from infrastructure.stage_sources import digest


def test_compatibility_adapter_runs_inherited_public_receipt(tmp_path,monkeypatch):
    from experiments.analyze_bear_gate31_material_continuation import verify_compatibility
    from experiments import bell_illumination_reference_gate15 as reference
    from experiments import cat_diffuse_compatibility_gate18 as witness
    from experiments import donut_relighting_gate6_v1 as quadrature
    from benchmarks import bell_geometry_e11
    from infrastructure import material_recovery_e13_evaluation as defaults
    from infrastructure import sphere_replay
    from scientific_variants import donut_tensor_d8 as tensor
    from scientific_variants import donut_tensor_initialization_d9 as start
    from scientific_variants import donut_tensor_shader_d8 as shader
    from scientific_variants import material_a_v1 as core

    receiving=tmp_path/'receiving'
    output=tmp_path/'compatibility'
    receiving.mkdir();output.mkdir();(receiving/'views').mkdir()
    ids=np.arange(6,54,2)
    normals=np.tile([0.,0.,1.],(24,1))
    np.savez(receiving/'views/49.npz',pixel_indices=ids,position=normals,normals=normals,outgoing=normals,
             shader_valid=np.ones(24,bool))
    write(receiving/'handoff.json',{'fixture':True})
    monkeypatch.setattr(native,'HANDOFF',receiving)
    monkeypatch.setattr(native,'OUT',output)
    monkeypatch.setattr(native,'handoff',lambda f,args:dict(compatibility_pixel_ids=ids))
    monkeypatch.setattr(bell_geometry_e11,'mesh_arrays',lambda p:(np.zeros((3,3)),np.zeros((1,3),dtype=np.int32)))
    monkeypatch.setitem(sys.modules,'raytracing',SimpleNamespace(RayTracer=lambda v,t:None))
    monkeypatch.setitem(sys.modules,'network',SimpleNamespace(
        field=SimpleNamespace(MCShadingNetwork=object,linear_to_srgb=None),
        renderer=SimpleNamespace(NeROMaterialRenderer=object)))
    model=SimpleNamespace(cuda=lambda: model,environment=lambda *a:nullcontext())
    monkeypatch.setattr(core,'native_classes',lambda *a:(None,None))
    monkeypatch.setattr(shader,'tensor_shader',lambda *a:None)
    monkeypatch.setattr(start,'weak_start_shader',lambda *a:lambda *b:model)
    monkeypatch.setattr(tensor,'frame',lambda n:n)
    monkeypatch.setattr(tensor,'chart_q',lambda *a:None)
    monkeypatch.setattr(defaults,'native_tensor_default',lambda _:nullcontext())
    monkeypatch.setattr(sphere_replay,'evaluation_scope',
                        lambda *a:nullcontext(dict(RNG_and_modes_restored=True)))
    from experiments import bell_neural_material_e16 as state
    monkeypatch.setattr(state,'state_hash',lambda _: 'constant')
    components=np.broadcast_to(np.array([.1,.1,.2])[None,:,None],(24,3,3)).copy()
    monkeypatch.setattr(witness,'observe_draw',lambda *a:dict(
        components=components,direction_sha256=np.zeros((2,32),np.uint8)))

    def integrate(view,materials,rows,grid,tracer,torch,charge):
        for key in ('independent_BRDF_point_directions','independent_shadow_directions'):
            charge(key,len(rows)*grid**2)
        components=np.broadcast_to(np.array([.1,.1,.2])[None,None,:,None],(1,len(rows),3,3)).copy()
        return dict(pixels=view['pixel_indices'][rows],components=components,
                    grid=np.array(grid),visibility=np.zeros(len(rows),np.int64))

    monkeypatch.setattr(quadrature,'integrate',integrate)
    fake_torch=SimpleNamespace(float32='float32',no_grad=nullcontext,manual_seed=lambda _:None,
        cuda=SimpleNamespace(manual_seed_all=lambda _:None),
        as_tensor=lambda array,**kw:SimpleNamespace(split=lambda *a,**kw:(None,None)))
    f=dict(protocol='fixture-continuation',work={'compatibility':dict(shader_calls=32,shadow_rays=1179648,
                independent_BRDF_point_directions=133693440,independent_shadow_directions=133693440)},
           compatibility_panel=dict(material=dict(director_projection_world_vector=[1,0,0],widths_major_minor=[.6,.4],
                                                  linear_color=[.4]*3,metallic=.5)),lights={'L1':{}},
           parent={'handoff':item(receiving/'handoff.json'),'compatibility_pixel_ids':ids.tolist()})
    args=SimpleNamespace(commit='c',freeze_sha256='f',authorization_sha256='a')
    charged=dict.fromkeys(f['work']['compatibility'],0)
    r={}
    def charge(key,count):
        charged[key]+=count
    native.compatibility(f,args,r,fake_torch,charge)
    public=native.admission(f,args,output/'public')
    assert public['phase']=='compatibility' and public['work']=={'shader_calls':32,'shadow_rays':1179648}
    assert public['gate']==r['gate'] and public['gate']['passed']
    expected=24*sum(n**2 for n in reference.m.parent.g.BASE)
    assert charged==dict(shader_calls=32,shadow_rays=1179648,
                         independent_BRDF_point_directions=expected,independent_shadow_directions=expected)
    r['work']=charged
    _,replayed=verify_compatibility(f,args,tmp_path,r)
    assert replayed==public['gate']
    assert {p.name for p in (output/'public').iterdir()}=={'admission.json','identity.json'}
    with pytest.raises(SignatureError,match='Unverified Bear native compatibility'):
        native.admission(f,SimpleNamespace(**dict(vars(args),freeze_sha256='parent')),output/'public')


def test_validation_indices_keep_raster_and_drive_inherited_writer(tmp_path):
    from experiments.train_bell_material_geometry_gate13_v3 import Acquisition
    ids=np.arange(700)+29
    full=np.zeros((512*384,3),np.float32)
    valid=ids%4!=0
    normals=np.ones((len(ids),3),np.float32)
    view=native.validation_rows(dict(position=normals,normals=normals,outgoing=normals,linear_rgb=normals,
                                     shader_valid=valid,pixel_indices=ids,hit_mask=np.zeros(len(full),bool),
                                     full_linear_rgb=full))
    np.testing.assert_array_equal(view['pixel_indices'],ids[valid])
    assert view['full_linear_rgb'] is full
    writer=Acquisition.__new__(Acquisition)
    writer.args=SimpleNamespace(output=tmp_path)
    writer.storage=SimpleNamespace(file=lambda p:None)
    writer.f={'support':{'cameras':[dict(camera=49,common=int(valid.sum()))]}}
    writer.draw_buffer=None
    writer.draw_seconds=0.
    n=int(valid.sum())
    for left,right in ((0,512),(512,n)):
        Acquisition.evaluation_draws(writer,0,49,np.arange(left,right),np.ones((8,right-left,3,3)))
    with np.load(tmp_path/'native-draws/step-00000-camera-49.npz',allow_pickle=False) as z:
        assert z['draws'].shape==(8,n,3,3)
        assert writer.draw_buffer is None


def test_held_restoration_rejects_other_signature_and_parent_payload(tmp_path,monkeypatch):
    from experiments import bell_neural_material_e16 as state
    from experiments import bell_nero_gate29 as checkpoint
    p=tmp_path/'checkpoint-10000.pth'
    p.write_bytes(b'fixture with no pickle')
    f=dict(protocol='material-continuation',acquisition_manifest={'sha256':'benchmark'})
    args=SimpleNamespace(commit='new',freeze_sha256='new-freeze',authorization_sha256='new-auth')
    label='donut_tensor_ambient_weak_start_v1'
    endpoint=dict(protocol=f['protocol'],commit=args.commit,freeze_sha256=args.freeze_sha256,
                  authorization_sha256=args.authorization_sha256,benchmark_sha256='benchmark',arm=native.ARM,
                  optimizer_returns=10000,status='complete',scientific_work_complete=True,cleanup_verified=True,
                  initial=dict(variant=label),outputs={p.name:item(p)},
                  learned_light_witnesses=[dict(step=10000,outer_sha256='outer',inner_sha256='inner')])
    payload=dict(protocol=f['protocol'],completed_updates=10000,freeze_sha256=args.freeze_sha256,arm=native.ARM,
                 variant=label,benchmark_sha256='benchmark',network_state_dict={'fixture':'state'})
    reads=[]
    restored=[]
    def load(*a,**kw):
        reads.append(a[0])
        return payload
    monkeypatch.setattr(native,'load_checked',load)
    monkeypatch.setattr(native,'strict_network_load',lambda *args:restored.append(args[1]))
    monkeypatch.setattr(checkpoint,'owned_checkpoint_read',lambda *a:nullcontext())
    monkeypatch.setattr(state,'state_hash',lambda light:light)
    model=SimpleNamespace(tensor_variant='D8-T',outer_light='outer',inner_light='inner')
    with pytest.raises(SignatureError,match='Foreign Bear endpoint'):
        native.restore_material(f,args,model,None,tmp_path,endpoint,{})
    assert reads==[]
    model.tensor_variant=label
    payload['freeze_sha256']='parent-freeze'
    with pytest.raises(SignatureError,match='Foreign Ambient endpoint payload'):
        native.restore_material(f,args,model,None,tmp_path,endpoint,{})
    assert not restored
    payload['freeze_sha256']=args.freeze_sha256
    receipt={}
    native.restore_material(f,args,model,None,tmp_path,endpoint,receipt)
    assert restored==[payload['network_state_dict']] and receipt['restored_material']['outer_sha256']=='outer'


def test_frozen_remaining_only_envelope_and_mounts():
    f=plan(ROOT/FREEZE,digest(ROOT/FREEZE))
    auth=authorization(f,'example',digest(ROOT/FREEZE))
    assert auth['owned_cpu_checkpoint_reads']=={'material':[2000,4000,6000,8000,10000],'held':[10000]}
    assert auth['geometry_checkpoint_reads']==0 and auth['work']['checkpoint_loads_max']==6
    assert auth['ordered_phases']==['compatibility','material','held','verify']
    assert f['reference_freeze_sha256']==f['parent']['identity']['freeze_sha256']
    assert f['parent']['validation_count']==10508
    with pytest.raises(SignatureError,match='Foreign Bear continuation freeze'):
        plan(ROOT/FREEZE,f['parent']['identity']['freeze_sha256'])
    launcher=(ROOT/'experiments/run_bear_gate31_material_continuation.sh').read_text()
    mount=launcher.split('launch material ',1)[1].split('stage-held',1)[0]
    assert set(x.split('dst=')[1].split(',')[0] for x in mount.splitlines() if 'dst=' in x)=={
        '/inputs/receiving','/inputs/initial/base.json','/inputs/initial/ambient.json','/inputs/admission'}
    assert 'src=$out/runtime-source,dst=/workspace,readonly' in launcher
    assert not any('publication_gate31/geometry-v2/' in key for key in f['sources'])
