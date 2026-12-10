"""Native phases for the pinned Bear geometry and Ambient material pipeline."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from audits.bear_gate31 import SIZE
from audits.bell_calibration_e11 import rays
from benchmarks import bear_gate31 as metrics
from benchmarks.bell_nero_gate29 import check, item, read, write
from experiments.bear_gate31_adapters import (
    APPEARANCE_SIZE, MATERIAL_VALIDATION_SIZE, VALIDATION_ID, geometry_train, material_train, run_geometry,
)
from infrastructure.g_checkpoint import load_checked,strict_network_load
from infrastructure.signatures import require

G_INPUT=Path('/inputs/training')
HANDOFF=Path('/inputs/receiving')
OUT=Path('/outputs')
ARM='Final-Ambient-Joint'


def numeric(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def capture(path,value):
    with path.open('xb') as stream:
        np.savez_compressed(stream,**value)


def image(path,shape):
    with Image.open(path) as im:
        require(im.mode=='RGB' and im.size==SIZE[::-1],'Unexpected staged RGB')
        if shape!=SIZE:
            im=im.resize(shape[::-1],resample=getattr(Image,'Resampling',Image).BOX)
        return np.array(im)


def cast(tracer,pose,k,shape,torch,charge):
    h,w=shape
    o,d=rays(pose,np.diag([w/SIZE[1],h/SIZE[0],1.])@k,h,w)
    charge('primary_rays',len(d))
    p,n,z=tracer.trace(torch.from_numpy(o.astype(np.float32)).cuda(),
                      torch.from_numpy(d.astype(np.float32)).cuda())
    return p.cpu().numpy(),n.cpu().numpy(),z.cpu().numpy().reshape(-1),d


def support_only(receiving,mask):
    """Image-mask gate for the material handoff. This uses fitting support only."""
    hit=receiving['hit_mask'];mask=np.asarray(mask).ravel().astype(bool)
    positive=np.zeros_like(hit)
    positive[receiving['pixel_indices']]=receiving['shader_valid']
    return dict(pixels=len(hit),photo_hits=int(mask.sum()),mesh_hits=int(hit.sum()),
        fitting_rows=int(positive.sum()),recovered_photo_foreground=int((positive&mask).sum()),
        excess_positive=int((positive&~mask).sum()),missing_photo_foreground=int((mask&~hit).sum()),
        nonpositive=int((hit&~positive).sum()),nonpositive_photo_foreground=int((mask&hit&~positive).sum()))


def geometry_endpoint(f,args,r,torch,charge,budget,persist,source):
    from benchmarks import bell_geometry_gate102 as policy
    from experiments.bell_geometry_gate11_evaluate import candidate,dense_field
    from experiments.bell_geometry_gate10_evaluate_v1 import sdf_consistency,surface_witnesses
    from experiments.bell_geometry_gate101 import Queries
    from experiments.bell_geometry_gate10_train_v1 import own_checkpoint,state_sha
    from experiments.bell_nero_gate29 import owned_checkpoint_read
    from raytracing import RayTracer
    from network import renderer
    from experiments.prepare_bear_gate31 import staged_members,TRAIN_ROLES
    import os
    import yaml

    g_result=Path('/inputs/G')
    training=read(g_result/'receipt.json')
    require(training['status']=='complete' and training['commit']==args.commit
            and training['freeze_sha256']==args.freeze_sha256 and training['authorization_sha256']==args.authorization_sha256
            and training['mask_policy']==f['mask_policy']
            and training['adam_returns']==300000 and training['step_1000_gate']['passed'],'Missing authenticated Bear G endpoint')
    selected=check(g_result/'checkpoints/model.pth',training['endpoint_checkpoint'])
    work=OUT/'workspace';work.mkdir();(work/'assets').symlink_to(source/'assets',target_is_directory=True)
    os.chdir(work)
    network=renderer.NeROShapeRenderer(yaml.safe_load((source/'configs/shape/real/bear.yaml').read_text()),training=False)
    r['checkpoint_loads']=0;r['checkpoint_window']=str(selected)
    try:
        with owned_checkpoint_read(torch,r):
            identity,state=own_checkpoint(selected,300000,network,torch,expected=training['endpoint_checkpoint'])
    finally:
        del r['checkpoint_window']
    strict_network_load(network,state['network_state_dict'],torch)
    del state
    network.cuda().eval()
    actual=state_sha(network.state_dict())
    require(actual==training['endpoint_network_sha256'],'Restored Bear geometry state differs')
    outside=np.load(check(Path('/inputs/domain.npy'),f['domain']['identity']),allow_pickle=False,mmap_mode='r')
    valid,any_inside=policy.domain_cells(outside)
    require(policy.cell_counts(valid,any_inside)==f['domain']['cell_counts'],'Detached unit-sphere domain')
    phase=dict(MC_attempts=0,MC_returns=0)
    r['geometry']=phase
    charge('SDF_grid_points',512**3)
    raw=dense_field(network,OUT,outside,torch,phase,budget,persist)
    v,t=candidate(raw,valid,any_inside,OUT,phase)
    charge('extractions',1)
    centers,normals,faces,vertices=surface_witnesses(v,t)
    points=np.concatenate((centers[faces],v[vertices])).astype(np.float32)
    normals=np.concatenate((-normals[faces],np.zeros((len(vertices),3))))
    query=Queries(network.sdf_network.sdf,torch,1536,512,r.setdefault('SDF_witness_work',{}))
    result,arrays=sdf_consistency(points,normals,query)
    charge('SDF_witness_points',result['raw_SDF_evaluations'])
    charge('SDF_gradient_points',query.gradient_points)
    capture(OUT/'SDF-witnesses.npz',arrays)
    r['SDF_gate']=result
    require(state_sha(network.state_dict())==actual,'Bear extraction altered weights')
    del raw,network
    torch.cuda.empty_cache()
    require(result['passed'],'Raw SDF consistency failed on the fixed Bear endpoint')
    data=staged_members(G_INPUT,f['acquisition_files'],TRAIN_ROLES,f['split'])
    tracer=RayTracer(v,t.astype(np.int32))
    fit=OUT/'receiving';fit.mkdir();(fit/'views').mkdir()
    from shutil import copyfile
    copyfile(OUT/'candidate.ply',fit/'mesh.ply')
    r['inventory']={}
    for role in TRAIN_ROLES:
        shape=SIZE if role=='train' else MATERIAL_VALIDATION_SIZE
        for name,camera in f['split'][role]:
            rgb=image(G_INPUT/role/'rgb'/name,shape)
            p,n,z,d=cast(tracer,*data[name],shape,torch,charge)
            points=metrics.receiving_rays(rgb,p,n,d,z)
            if role=='train':
                with Image.open(G_INPUT/role/'mask'/Path(name).with_suffix('.png')) as mask:
                    observed=np.asarray(mask)==255
                r['inventory'][str(camera)]=support_only(points,observed)
                del points['full_linear_rgb']
            capture(fit/'views'/f'{camera}.npz',points)
        budget();persist()
    rows=r['inventory'].values()
    good=sum(x['recovered_photo_foreground'] for x in rows)
    recall=good/sum(x['photo_hits'] for x in rows)
    precision=good/max(sum(x['fitting_rows'] for x in rows),1)
    threshold=f['geometry_gate']
    r['material_handoff']=dict(checkpoint=identity,mesh=item(fit/'mesh.ply'),pool=sum(x['fitting_rows'] for x in rows),
                              precision=precision,recall=recall,reconstruction_only=True,mask_policy=f['mask_policy'],
                              eligible=precision>=threshold['minimum_precision'] and recall>=threshold['minimum_recall'])
    if not r['material_handoff']['eligible']:
        return
    v49=numeric(fit/'views'/f'{VALIDATION_ID}.npz')
    eligible=np.flatnonzero(v49['shader_valid'])
    require(len(eligible)>=24,'No compatibility panel on the Bear receiving geometry')
    panel=eligible[np.linspace(0,len(eligible)-1,24,dtype=int)]
    material=dict(r['material_handoff'],commit=args.commit,freeze_sha256=args.freeze_sha256,
                  authorization_sha256=args.authorization_sha256,
                  validity_count=len(eligible),compatibility_pixel_ids=v49['pixel_indices'][panel].tolist(),
                  fit_counts={c:x['fitting_rows'] for c,x in r['inventory'].items()})
    from benchmarks.bell_practical_joint_gate23 import index_hash
    material['index_sha256']=index_hash(material['pool'])
    material['files']={p.relative_to(fit).as_posix():item(p) for p in fit.rglob('*') if p.is_file()}
    write(fit/'handoff.json',material)


def handoff(f,args,root=None):
    root=HANDOFF if root is None else root
    path=root/'handoff.json'
    keys=('commit','freeze_sha256','authorization_sha256')
    if 'parent' in f:
        parent=f['parent']
        expected=parent['handoff']
        origin=parent['identity']
    else:
        expected=item(path)
        origin={k:getattr(args,k) for k in keys}
    archive=read(check(path,expected))
    require(archive['eligible'] and archive['mask_policy']==f['mask_policy']
            and all(archive[k]==origin[k] for k in keys),'Unverified Bear reconstructed support')
    from benchmarks.bell_practical_joint_gate23 import verify_files
    verify_files(root,dict(archive['files'],**{'handoff.json':expected}))
    return archive


def compatibility_work(f):
    return {key:f['work']['compatibility'][key] for key in ('shader_calls','shadow_rays')}


def admission(f,args,root):
    from experiments.bear_gate31 import identity
    require({p.name for p in root.iterdir()}=={'admission.json','identity.json'},
            'Only scalar compatibility admission applies')
    value=read(check(root/'admission.json',read(root/'identity.json')))
    expected=f['parent']['handoff'] if 'parent' in f else item(HANDOFF/'handoff.json')
    require(all(value[k]==v for k,v in identity(f,args,'compatibility').items())
            and value['work']==compatibility_work(f)
            and value['handoff']==expected
            and value['gate']['passed'] and value['gate']['precision_adequate'],
            'Unverified Bear native compatibility')
    return value


def compatibility(f,args,r,torch,charge):
    """The Gate 23 synthetic tuple checks the renderer in a disjoint process."""
    from experiments import render_bell_practical_joint_gate23 as base
    from experiments.bell_illumination_reference_gate15 import paired
    from experiments.donut_relighting_gate6_v1 import integrate
    from benchmarks.bell_geometry_e11 import mesh_arrays
    from raytracing import RayTracer
    a=handoff(f,args)
    v,t=mesh_arrays(HANDOFF/'mesh.ply')
    tracer=RayTracer(v,t.astype(np.int32))
    v=numeric(HANDOFF/'views'/f'{VALIDATION_ID}.npz')
    pixels=np.asarray(a['compatibility_pixel_ids'])
    sel=panel_rows(v,pixels)
    panel=dict(pixel_indices=pixels,**{k:v[k][sel].astype(float) for k in ('position','normals','outgoing')})
    spec=dict(compatibility_panel=f['compatibility_panel'], lights={'L1':f['lights']['L1']},
              compatibility_work=compatibility_work(f))
    material=base.fixed_material(panel,spec['compatibility_panel']['material'])
    configuration=SimpleNamespace(ROLES=('truth',),POINT_BATCH=4,DIRECTION_CHUNK=16384,LIGHT=f['lights']['L1'])
    integral=FunctionType(integrate.__code__,dict(integrate.__globals__,g=configuration))
    ref=OUT/'private';ref.mkdir()

    def fetch(ids,grid,kind):
        with torch.no_grad():
            z=integral(panel,{'truth':material},ids['rows'],grid,tracer,torch,charge)
        z['components']=np.moveaxis(z['components'],0,1)
        capture(ref/f'{kind}-{grid}.npz',z)
        return z

    state,refined,gates=paired(pixels,fetch,('truth',),0,24)
    capture(ref/'compatibility.npz',state)
    write(ref/'receipt.json',dict(outputs={'compatibility.npz':item(ref/'compatibility.npz')},
                                 refined=refined,convergence=gates))
    probe=FunctionType(base.compatibility.__code__,dict(base.compatibility.__globals__,panel_view=lambda f,p:panel))
    public=probe(spec,args,{'reference':ref},torch,tracer,lambda n,z:capture(OUT/n,z),charge,r)
    public.update(protocol=f['protocol'],handoff=item(HANDOFF/'handoff.json'))
    directory=OUT/'public';directory.mkdir()
    write(directory/'admission.json',public)
    write(directory/'identity.json',item(directory/'admission.json'))


def panel_rows(view,pixels):
    indices=view['pixel_indices']
    selected=np.searchsorted(indices,pixels)
    require(len(pixels)==24 and (selected<len(indices)).all()
            and np.array_equal(indices[selected],pixels) and view['shader_valid'][selected].all(),
            'Foreign Bear compatibility panel')
    return selected


def validation_rows(view):
    """Compact the native draw ledger rows and preserve the full raster separately."""
    use=view['shader_valid']
    return dict(view,**{k:view[k][use] for k in (
        'pixel_indices','position','normals','outgoing','linear_rgb','shader_valid')})


@contextmanager
def roundtrips(torch,out,r):
    """Only the five locally produced A checkpoints can be deserialized."""
    original_save,original_load=torch.save,torch.load
    from experiments.bear_gate31_adapters import A_KEEP
    permitted={out/f'checkpoint-{s:05d}.pth' for s in A_KEEP}
    saved={}
    def save(value,path,*args,**kwargs):
        require(path in permitted and path not in saved and not path.exists(),'Foreign Ambient checkpoint write')
        original_save(value,path,*args,**kwargs)
        saved[path]=item(path)
    def load(path,*,map_location):
        require(path in saved and map_location=='cpu','Foreign Ambient checkpoint read')
        expected=saved.pop(path)
        with patch.object(torch,'load',original_load):
            result=load_checked(path,expected['sha256'],torch,trusted=True)
        r['checkpoint_loads']+=1
        return result
    with patch.object(torch,'save',save),patch.object(torch,'load',load):
        yield
    require(not saved and r['checkpoint_loads']==len(A_KEEP),'Ambient roundtrip inventory incomplete')


def material(f,args,r,torch):
    from experiments import train_bell_practical_joint_gate23 as base
    from benchmarks import bell_practical_joint_gate23 as m
    from experiments.train_bell_dense_known_l2_v1 import RecordedPositions
    from experiments.train_bell_tensor_gate16 import TensorSamplingAudit
    from infrastructure.bell_material_storage_gate13 import OutputBytes
    from infrastructure.verified_ray_backend import identity
    from experiments.bell_illumination_reference_gate15 import validate_runtime

    a=handoff(f,args)
    require(not (OUT/ARM).exists(),'Bear Ambient output is not fresh')
    validation={VALIDATION_ID:numeric(HANDOFF/'views'/f'{VALIDATION_ID}.npz')}
    count=int(validation[VALIDATION_ID]['shader_valid'].sum())
    work=m.work({'validation':count})
    require(set(work)==set(f['work']['A_train'])
            and all(work[k]<=f['work']['A_train'][k] for k in work),'Actual material work exceeds frozen ceiling')
    if 'parent' in f:
        require(count==f['parent']['validation_count']==a['validity_count']
                and work==f['exact_material_work'],'Detached Bear material work or validation count')
    public=Path('/inputs/admission')
    receipt=admission(f,args,public)
    args.phase=ARM
    args.output=OUT/ARM
    args.oracle=args.benchmark=HANDOFF
    args.admission=args.verification=HANDOFF/'handoff.json'
    args.initial=check(Path('/inputs/initial/base.json'),f['initial']['base'])
    args.arm_initial=check(Path('/inputs/initial/ambient.json'),f['initial']['ambient'])
    args.initial_sha256=f['initial']['base']['sha256']
    args.benchmark_sha256=f['acquisition_manifest']['sha256']
    args.image_id=f['image'];args.authorization=Path('/authorization.json')
    args.freeze=m.ROOT/f['freeze_path']
    validate_runtime((HANDOFF,public,Path('/inputs/initial'),args.authorization))
    recipe=dict(f['recipe'],geometry='Bear-300k-G',initial_sha256=args.initial_sha256,
                benchmark_generation_sha256=args.benchmark_sha256,protocol=f['protocol'],work=work,
                limits=dict(f['recipe']['limits'],**work,inner_seconds=f['resources']['material_inner_seconds']-30))
    support=dict(cameras=[dict(camera=VALIDATION_ID,common=count)],
                 fit=a['pool'],photometric_index_sha256=a['index_sha256'])

    class Acquisition(base.Acquisition):
        PANEL=(VALIDATION_ID,)
        SPLITS=dict(fitting=[i for _,i in f['split']['train']],validation=[VALIDATION_ID],held_out=[])
        ADMISSION=f['acquisition_manifest']['sha256']

        def __init__(self):
            self.f=dict(f,recipe=recipe,support=support)
            self.p=dict(data=HANDOFF,compatibility=public)
            self.kind='Bear-300k-G'
            self.args=args
            self.record=self.sampling=self.draw_buffer=None
            self.draw_seconds=0.
            self.anchors={}
            self.storage=OutputBytes(args.output,f['resources']['native_output_bytes'])

        def runtime(self,args):
            if 'parent' in f:
                from experiments.bear_gate31_material_continuation import authorization
            else:
                from experiments.bear_gate31 import authorization
            exact=authorization(f,args.commit,args.freeze_sha256)
            require(read(args.authorization)==exact,'Authorized Bear training identity differs')
            return (dict(self.f,arm_training=recipe,tensor_training=dict(recipe,arms=['D9-T','D9-C'],
                         initialization_policy='validated_D9_weak_start_v1',surface_q_enabled=False)),
                    dict(exact,geometry_admission_sha256=item(HANDOFF/'handoff.json')['sha256']))

        def dataset(self,freeze,root,admission,verification):
            require(root==HANDOFF and admission==verification==HANDOFF/'handoff.json','Foreign Bear dataset')
            if self.record is not None:
                self.record.verify(a['index_sha256'])
            source=f['parent']['identity']['freeze_sha256'] if 'parent' in f else args.freeze_sha256
            return dict(freeze_sha256=source),validation

        def geometry(self,freeze,path):
            from benchmarks.bell_geometry_e11 import mesh_arrays
            require(path==HANDOFF,'Foreign Bear geometry address')
            v,t=mesh_arrays(check(HANDOFF/'mesh.ply',a['mesh']))
            return dict(vertices_native=v,triangles=t),None,dict(mesh=a['mesh'])

        def fit_pool(self,data):
            require(self.record is None,'Only one fitting pool allowed')
            parts=[]
            for camera in self.SPLITS['fitting']:
                z=numeric(HANDOFF/'views'/f'{camera}.npz')
                use=z['shader_valid']
                require(int(use.sum())==a['fit_counts'][str(camera)],'Bear fitting support changed')
                parts.append({k:z[k][use] for k in ('position','normals','outgoing','linear_rgb')})
            pool={k:np.concatenate([d[k] for d in parts]) for k in parts[0]}
            require(len(pool['position'])==a['pool'],'Bear fitting pool count differs')
            self.record=RecordedPositions(pool['position'],args.output)
            self.sampling=TensorSamplingAudit(args.output,recipe['representation']['training_tape_seed_offset'])
            for path in (self.record.path,self.sampling.path,self.sampling.gaussian):
                self.storage.file(path)
            return dict(pool,position=self.record)

        def compatibility_admitted(self,data,tensor,report):
            v=data[VALIDATION_ID];ids=np.asarray(a['compatibility_pixel_ids'])
            selected=panel_rows(v,ids)
            report.update(native_reference_gate=receipt['gate'],compatibility_diffuse=receipt['diffuse_witness'])
            return tuple(tensor(v[k][selected]) for k in ('position','normals','outgoing'))

        @staticmethod
        def freeze(path,sha):
            if 'parent' in f:
                from experiments.bear_gate31_material_continuation import plan
                return plan(path,sha)
            from experiments.bear_gate31 import plan
            return plan(sha)

    # Validation NPZ rows retain non-positive hits for counts. The inherited
    # native draw observer indexes positive rows densely within its one view.
    validation[VALIDATION_ID]=validation_rows(validation[VALIDATION_ID])
    ns=dict(__name__='bear_gate31_native_A',
        __file__=str(m.ROOT/'experiments/donut_material_recovery_v1.py'))
    exec(compile(material_train(),'bear-gate31-A-train','exec'),ns)
    ns.update(SHADER=m.original.g16.SHADER,POLICY=m.original.g13.POLICY,
              HEIGHT=MATERIAL_VALIDATION_SIZE[0],WIDTH=MATERIAL_VALIDATION_SIZE[1],VALIDATION_ID=VALIDATION_ID)
    r['checkpoint_loads']=0
    with roundtrips(torch,args.output,r):
        ns['train'](args,acquisition=Acquisition())
    endpoint=read(args.output/'recovery.json')
    require(endpoint['optimizer_returns']==10000 and endpoint['counters']==work
            and endpoint['status']=='complete' and endpoint['cleanup_verified']
            and endpoint['backend']==identity(),'Incomplete Bear material receipt')
    r.update(material_receipt=item(args.output/'recovery.json'),exact_material_work=work,backend=endpoint['backend'],
             compatibility_admission=item(public/'admission.json'))


def restore_material(f,args,model,torch,root,rec,r):
    """Restore only the continuation's admitted fresh final Ambient state."""
    from experiments.bell_neural_material_e16 import state_hash
    from experiments.bell_nero_gate29 import owned_checkpoint_read

    require(rec['protocol']==f['protocol'] and rec['commit']==args.commit
            and rec['freeze_sha256']==args.freeze_sha256 and rec['authorization_sha256']==args.authorization_sha256
            and rec['arm']==ARM and rec['optimizer_returns']==10000 and rec['status']=='complete'
            and rec['scientific_work_complete'] and rec['cleanup_verified']
            and rec['initial']['variant']==model.tensor_variant,
            'Foreign Bear endpoint')
    path=check(root/'checkpoint-10000.pth',rec['outputs']['checkpoint-10000.pth'])
    r['checkpoint_loads']=0;r['checkpoint_window']=str(path)
    try:
        with owned_checkpoint_read(torch,r):
            cp=load_checked(path,rec['outputs'][path.name]['sha256'],torch,trusted=True)
    finally:
        del r['checkpoint_window']
    require(cp['protocol']==f['protocol'] and cp['completed_updates']==10000
            and cp['freeze_sha256']==args.freeze_sha256 and cp['arm']==ARM
            and cp['variant']==model.tensor_variant
            and cp['benchmark_sha256']==f['acquisition_manifest']['sha256']==rec['benchmark_sha256'],
            'Foreign Ambient endpoint payload')
    strict_network_load(model,cp['network_state_dict'],torch)
    del cp
    light=rec['learned_light_witnesses'][-1]
    require(light['step']==10000 and light['outer_sha256']==state_hash(model.outer_light)
            and light['inner_sha256']==state_hash(model.inner_light),'Restored Bear light state differs')
    r['restored_material']=dict(checkpoint=rec['outputs'][path.name],variant=model.tensor_variant,
                               outer_sha256=light['outer_sha256'])


def held(f,args,r,torch,charge,persist):
    from benchmarks import bell_practical_joint_gate23 as core
    from benchmarks.bell_geometry_e11 import mesh_arrays
    from benchmarks.bell_reference_e11 import environment
    from experiments.bear_gate31 import HELD_MASK_ROLE
    from experiments.bell_neural_material_e16 import state_hash
    from experiments.prepare_bear_gate31 import staged_members
    from infrastructure.material_recovery_e13_evaluation import native_tensor_default
    from infrastructure.sphere_replay import evaluation_scope
    from infrastructure.sphere_visuals import write_view
    from scientific_variants.material_a_v1 import native_classes
    from scientific_variants.donut_tensor_shader_d8 import tensor_shader
    from scientific_variants.donut_tensor_initialization_d9 import weak_start_shader
    from network import field,renderer
    from raytracing import RayTracer

    archive=handoff(f,args)
    ep=Path('/inputs/A')/ARM
    if 'parent' in f:
        from experiments.bell_illumination_reference_gate15 import validate_runtime
        validate_runtime((HANDOFF,Path('/inputs/A'),Path('/inputs/held'),Path('/inputs/held-manifest.json')))
        train=read(Path('/inputs/A/receipt.json'))
        from experiments.bear_gate31 import identity
        require(all(train[k]==v for k,v in identity(f,args,'material').items())
                and train['parent_geometry']==f['parent']['identity']
                and train['status']=='complete' and train['cleanup_verified']
                and train['checkpoint_loads']==5 and train['work']==f['exact_material_work'],
                'Detached Bear training receipt')
        rec=read(check(ep/'recovery.json',train['material_receipt']))
    else:
        rec=read(ep/'recovery.json')
    vertices,faces=mesh_arrays(check(HANDOFF/'mesh.ply',archive['mesh']))
    tracer=RayTracer(vertices,faces.astype(np.int32))
    def trace(o,d):
        a,b,c=tracer.trace(o,d)
        return a,b,c.reshape(-1,1),c.reshape(-1)<10
    cls,_=native_classes(field.MCShadingNetwork,renderer.NeROMaterialRenderer,
                          'A_corrected_core_v1',field.linear_to_srgb)
    model=weak_start_shader(tensor_shader(cls,field.linear_to_srgb))(deepcopy(core.original.g16.SHADER),trace).cuda()
    model.select_tensor_representation('D9-T')
    model.cuda().eval()
    restore_material(f,args,model,torch,ep,rec,r)
    before=state_hash(model)
    fheld=read(Path('/inputs/held-manifest.json'))
    require(fheld['commit']==args.commit and fheld['freeze_sha256']==args.freeze_sha256
            and fheld['authorization_sha256']==args.authorization_sha256
            and fheld['mask_role']==HELD_MASK_ROLE,'Detached held staging receipt')
    source=Path('/inputs/held')
    data=staged_members(source,fheld['files'],('held_view_nvs',),f['split'])
    h,w=APPEARANCE_SIZE
    r['cases']={}
    tensor=lambda v:torch.from_numpy(np.ascontiguousarray(v,dtype=np.float32)).cuda()
    keys={'kd':3,'mx':1,'my':1,'metallic':1,'rotation':2,'rotation_raw':2,'tangents':3,'bitangents':3,'normals':3}
    head_keys=tuple(keys)
    names=('linear_rgb','linear_diffuse','linear_specular')
    recipe=f['recipe']['representation']

    def run_view(camera,route,view):
        rows=np.flatnonzero(view['shader_valid'])
        ids=view['pixel_indices'][rows]
        require(len(ids)>0,'No positive-facing held geometry')
        maps={k:np.zeros((h*w,n),np.float32) for k,n in keys.items()}
        for n in names:
            maps[n]=np.zeros((h*w,3),np.float32)
        uncertainty=np.zeros((h*w,3,3),np.float32)
        callback=(lambda p,d:field.MCShadingNetwork.predict_outer_lights(model,p,d)) if route=='learned' else (
                  lambda p,d:environment(d,f['lights'][route]))
        routed=dict(calls=0)
        def oracle_or_learned(points,directions):
            routed['calls']+=1
            return callback(points,directions)
        with evaluation_scope(model,torch,np) as scope,native_tensor_default(torch),model.environment(
                oracle_or_learned,'bear-'+route):
            for start in range(0,len(ids),512):
                take=rows[start:start+512];pix=ids[start:start+512]
                p,n,d=(tensor(view[k][take]) for k in ('position','normals','outgoing'))
                draws=[]
                for j in range(8):
                    seed=800000+camera*200000+start+j
                    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                    charge('shader_calls',1);charge('shadow_rays',len(take)*1536)
                    with torch.no_grad():
                        outputs=model(p,d,n,None,10000,False,
                                      tape_seed=recipe['evaluation_tape_seed_offset']+seed,export=j==7)
                    x=np.stack([outputs[k].cpu().numpy() for k in names],axis=1)
                    require(np.isfinite(x).all() and (x>=0).all(),'Invalid Bear held radiometry')
                    draws.append(x)
                mean=np.mean(draws,axis=0)
                for j,k in enumerate(names):
                    maps[k][pix]=mean[:,j]
                uncertainty[pix]=np.std(draws,axis=0,ddof=1)/np.sqrt(8)
                for k in head_keys:
                    maps[k][pix]=outputs[k].cpu().numpy().reshape(len(take),-1)
        require(scope['RNG_and_modes_restored'] and model._environment is None and routed['calls']>0,
                'Bear held lighting, RNG or mode witness failed')
        maps={k:x.reshape(h,w,-1) for k,x in maps.items()}
        mask=np.zeros(h*w,bool);mask[ids]=True
        maps.update(hit_mask=mask.reshape(h,w),linear_gt=view['full_linear_rgb'].reshape(h,w,3))
        for lin,rgb in zip(names,('rgb_pr','diffuse_color','specular_color')):
            maps[rgb]=field.linear_to_srgb(tensor(maps[lin])).cpu().numpy()
        maps['rgb_gt']=field.linear_to_srgb(tensor(maps['linear_gt'])).cpu().numpy()
        directory=OUT/f'{camera}-{route}'
        if route=='learned':
            write_view(directory,maps,dict(arm=ARM,route=route,view=camera),np)
        else:
            directory.mkdir()
        capture(directory/'rgb-and-support.npz',dict(linear_rgb=maps['linear_rgb'],
            linear_diffuse=maps['linear_diffuse'],linear_specular=maps['linear_specular'],srgb=maps['rgb_pr'],
            trace_hit=view['hit_mask'].reshape(h,w),shaded=maps['hit_mask'],standard_error=uncertainty.reshape(h,w,3,3)))
        return dict(shaded=len(ids),trace_hits=int(view['hit_mask'].sum()),path=directory.name,
                    lighting_dispatch_calls=routed['calls'],rng_restored=True,
                    capture_sha256=item(directory/'rgb-and-support.npz')['sha256'])

    for name,camera in f['split']['held_view_nvs']:
        rgb=image(source/'held_view_nvs/rgb'/name,APPEARANCE_SIZE)
        p,n,z,d=cast(tracer,*data[name],APPEARANCE_SIZE,torch,charge)
        view=metrics.receiving_rays(rgb,p,n,d,z)
        for route in ['learned',*f['relighting_views'].get(str(camera),[])]:
            r['cases'][f'{camera}-{route}']=run_view(camera,route,view)
            persist()
    require(state_hash(model)==before and r['checkpoint_loads']==1,'Bear held weights or owned-load inventory changed')
