"""Independent HDR-only relighting and fixed Beckmann geometry controls.

All held queries occur in a separate worker with numeric endpoint weights.
The Cycles finite-source comparison remains a separate model-family diagnostic.
"""
from copy import deepcopy
from pathlib import Path
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks import bell_practical_joint_gate23 as gate23
from experiments import render_bell_practical_joint_gate23 as inherited
from experiments import bell_illumination_reference_gate15 as reference
from experiments import analyze_sphere_stage2_reference as analysis
from experiments import sphere_stage2_material_inputs as material
from experiments import sphere_stage2_compatibility as compat
from infrastructure.signatures import require

ROLES=('recovered/estimated','recovered/HDR','recovered/rotated-HDR','fixed/HDR','fixed/rotated-HDR')


def hdr_lookup(torch,hdr,directions,rotated):
    d=directions
    if rotated:
        d=torch.stack((d[...,1],-d[...,0],d[...,2]),dim=-1)
    height,width=hdr.shape[:2]
    u=torch.remainder(.5-torch.atan2(d[...,1],d[...,0])/(2*np.pi),1.)
    v=torch.acos(torch.clamp(d[...,2]/torch.linalg.norm(d,dim=-1),-1,1))/np.pi
    x=u*width-.5
    y=v*height-.5
    x0,y0=x.floor().long(),y.floor().long()
    a,b=(x-x0)[...,None],(y-y0)[...,None]
    upper=(1-a)*hdr[y0.clamp(0,height-1),x0%width]+a*hdr[y0.clamp(0,height-1),(x0+1)%width]
    lower=(1-a)*hdr[(y0+1).clamp(0,height-1),x0%width]+a*hdr[(y0+1).clamp(0,height-1),(x0+1)%width]
    return analysis.STRENGTH*((1-b)*upper+b*lower)


def fixed(view,defined):
    labels=material.material_labels(view['position'],view['normals'])
    valid=defined&labels['eligible']
    # A harmless numeric placeholder prevents NaNs in the undefined rows;
    # the independently integrated control never evaluates these rows.
    axes=np.cross(view['normals'],np.eye(3)[abs(view['normals']).argmin(1)])
    axes/=np.linalg.norm(axes,axis=1,keepdims=True)
    axes[valid]=labels['major'][valid]
    return dict(axis=axes,widths_major_minor=np.tile([labels['ggx_major'],labels['ggx_minor']],(len(valid),1)),
                color=np.tile(labels['base_color'],(len(valid),1)),metallic=np.full((len(valid),1),labels['metallicity'])),valid


def receiver(f,p,c):
    z=gate23.numeric(gate23.check(p['held']/f'evaluation/{c}.npz',f['held_files'][f'evaluation/{c}.npz']))
    panel=analysis.held_panel()
    ids=np.intersect1d(z['pixel_indices'],panel,assume_unique=True)
    ix=np.searchsorted(z['pixel_indices'],ids)
    require(len(ids)>0,'Empty held panel support')
    return {k:np.asarray(z[k][ix],np.float64) if k!='pixel_indices' else ids
            for k in ('pixel_indices','position','normals','outgoing')}


def oracle_views(f,p,charge):
    import open3d as o3d
    from experiments.score_sphere_nero import scene,cast
    from benchmarks.sphere_pair import primary
    with np.load(gate23.check(p['oracle'],f['oracle_identity']),allow_pickle=False) as z:
        vertices,triangles=z['vertices'],z['faces']
    scene_obj,keep=scene(o3d,vertices,triangles,4)
    require(keep.all(),'Oracle mesh degenerate')
    panel=analysis.held_panel()
    y,x=np.divmod(panel,270)
    src=(4*y+1)*1080+4*x+1
    views={}
    for c,matrices in f['held_calibration'].items():
        pose,k=map(np.asarray,matrices)
        origin,direction=primary(pose,k,src)
        rays=np.column_stack((np.broadcast_to(origin,direction.shape),direction)).astype('f4')
        charge('oracle_primary_rays',len(rays))
        depth,n,_=cast(scene_obj,rays,o3d,4)
        hits=np.flatnonzero(np.isfinite(depth)&(depth>0))
        xyz=rays[hits,:3]+depth[hits,None]*rays[hits,3:]
        normal=n[hits]
        require(((normal*xyz).sum(1)>0).all(),'Oracle triangle winding differs')
        valid=(normal*(-direction[hits])).sum(1)>0
        ix=hits[valid]
        views[int(c)]=dict(pixel_indices=panel[ix],position=xyz[valid].astype(np.float64),
                           normals=normal[valid].astype(np.float64),outgoing=-direction[ix].astype(np.float64))
    return vertices,triangles,views


def restore(f,args,p,tracer,torch):
    from network import field,renderer
    from scientific_variants.material_a_v1 import native_classes
    from scientific_variants.donut_tensor_shader_d8 import tensor_shader
    from scientific_variants.donut_tensor_initialization_d9 import weak_start_shader
    from experiments.bell_neural_material_e16 import state_hash
    from experiments.bell_joint_held_gate20 import numeric_state_hash
    from experiments.sphere_stage2_joint_plan import training_receipt

    r=training_receipt(f,args,p['endpoint'],check_files=False)
    native,_=native_classes(field.MCShadingNetwork,renderer.NeROMaterialRenderer,'A_corrected_core_v1',field.linear_to_srgb)
    def trace(o,d):
        a,b,z=tracer.trace(o,d)
        return a,b,z.reshape(-1,1),z.reshape(-1)<10
    shader=weak_start_shader(tensor_shader(native,field.linear_to_srgb))(deepcopy(gate23.original.g16.SHADER),trace).cuda()
    shader.select_tensor_representation('D9-T')
    shader.cuda()
    name='step-10000/material-state.npz'
    state=gate23.numeric(gate23.check(p['endpoint']/name,r['outputs'][name]))
    require(numeric_state_hash(state)==r['endpoint_numeric_state_sha256'],'Detached numeric endpoint')
    shader.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()},strict=True)
    shader.eval().requires_grad_(False)
    require(state_hash(shader)==r['endpoint_numeric_state_sha256'],'Held numeric state reload differs')
    def learned(d):
        return field.MCShadingNetwork.predict_outer_lights(shader,None,d.to(torch.float32))
    return shader,learned,r


def predicted_field(shader,view,torch,charge):
    from benchmarks.donut_relighting_gate6_v1 import physical_axes
    fields=[]
    for begin in range(0,len(view['pixel_indices']),512):
        end=begin+512
        position,normals=(torch.as_tensor(view[k][begin:end],device='cuda',dtype=torch.float32)
                          for k in ('position','normals'))
        charge('material_predictor_points',len(position))
        q,frame,color,metallic=shader.predict_tensor(position,normals)
        world=frame.double()@q@frame.double().transpose(1,2)
        fields.append((world.cpu().numpy(),color.cpu().numpy(),metallic.cpu().numpy()))
    q,color,metallic=(np.concatenate(items) for items in zip(*fields))
    widths,axis,_=physical_axes(q,view['normals'])
    return dict(Q_world=q,color=color.astype(np.float64),metallic=metallic.astype(np.float64),
                axis=axis,widths_major_minor=widths)


def held(f,args,p,torch,tracer,record,charge,r):
    from experiments.cat_confirmation_render_gate18 import solve
    from raytracing import RayTracer
    from benchmarks import bell_reference_e11
    from experiments.bell_neural_material_e16 import state_hash

    hdr=torch.from_numpy(np.load(gate23.check(p['hdr'],f['HDR_identity']),allow_pickle=False)).cuda()
    def light(d,definition):
        return hdr_lookup(torch,hdr,d,definition['rotated'])
    shader,learned,trained=restore(f,args,p,tracer,torch)
    # Reloaded directional model must reproduce the saved endpoint map.
    from experiments.bell_joint_held_gate20 import validate_reloaded_map
    r['light_reload']=validate_reloaded_map(p['endpoint'],trained,learned,torch)
    # Direct fixed-material reference is generated once per held arm only if
    # explicitly included in the authorized plan. Other arm reuses its captures.
    generated=f['oracle_reference_generation']
    if generated:
        vertices,triangles,truth=oracle_views(f,p,charge)
        oracle_tracer=RayTracer(vertices.astype(np.float32),triangles.astype(np.int32))
    else:
        control=gate23.read(p['oracle_control']/'receipt.json')
        expected=compat.identity(dict(f,receiving_arm='N-A'),args,'held')
        require(all(control.get(k)==v for k,v in expected.items()) and
                control['status']=='complete' and control['cleanup_verified'], 'Foreign shared oracle capture')
        truth={int(c):gate23.numeric(gate23.check(p['oracle_control']/f'view-{c}.npz',
               control['outputs'][f'view-{c}.npz'])) for c in f['held_calibration']}
    inherited.held_integrate.lights={'L1':{'rotated':False},'third':{'rotated':True}}
    total=oracle_total=0
    r['views']={}
    with patch.object(bell_reference_e11,'environment',light):
        for c in sorted(truth):
            oracle=truth[c]
            if generated:
                params,defined=fixed(oracle,np.ones(len(oracle['pixel_indices']),bool))
                oracle={k:v[defined] for k,v in oracle.items()}
                params={k:v[defined] for k,v in params.items()}
                # Dedicated two-role version of the original integrator.
                state,refined,gates=integrate_oracle(oracle,params,oracle_tracer,torch,charge,light,record,c,oracle_total)
                oracle_total+=len(refined)
                record(f'view-{c}.npz',oracle)
                record(f'oracle-{c}.npz',state)
            view=receiver(f,p,c)
            recovered=predicted_field(shader,view,torch,charge)
            common=np.intersect1d(view['pixel_indices'],oracle['pixel_indices'],assume_unique=True)
            recv=np.searchsorted(view['pixel_indices'],common)
            src=np.searchsorted(oracle['pixel_indices'],common)
            matched=np.zeros(len(view['pixel_indices']),bool)
            matched[recv]=np.linalg.norm(view['position'][recv]-oracle['position'][src],axis=1)<=f['correspondence_distance']
            truth_field,defined=fixed(view,matched)
            fields=dict(recovered=recovered,true=truth_field)
            valid=dict(recovered=np.ones(len(matched),bool),true=defined)
            def fetch(ids,n,kind):
                z=inherited.held_integrate(view,fields,valid,ids['rows'],n,tracer,learned,torch,charge)
                record(f'{c}-{kind}-{n}.npz',z)
                return z
            state,refined,gates=solve(view['pixel_indices'],fetch,ROLES,total,f['held_refinement_cap'])
            total+=len(refined)
            record(f'camera-{c}.npz',state)
            record(f'material-{c}.npz',dict(pixel_indices=view['pixel_indices'],**recovered,
                   fixed_defined=defined,position=view['position'],normals=view['normals'],
                   fixed_axis=truth_field['axis']))
            r['views'][str(c)]=dict(refined=refined,convergence=gates,receiving_rows=len(matched),
                                   matching_rows=int(matched.sum()),fixed_defined=int(defined.sum()))
    require(state_hash(shader)==trained['endpoint_numeric_state_sha256'],'Held queries changed the endpoint')


def integrate_oracle(view,params,tracer,torch,charge,light,record,c,total):
    from experiments import donut_relighting_gate6_v1 as base
    # Two lights, identical fixed material, under a shared visibility query.
    from experiments.bell_tensor_gate16_v2 import replace
    import inspect
    text=replace(inspect.getsource(base.integrate),(
        ('            light = environment(wi,g.LIGHT)','            lights = [environment(wi,g.LIGHTS[name]) for name in g.ROLES]'),
        ('                rgb[i] += weighted_components(torch,fd,fs,light,cosine,visible,weight)',
         '                rgb[i] += weighted_components(torch,fd,fs,lights[i],cosine,visible,weight)'),
    ))
    roles=('original','rotated')
    namespace=dict(g=SimpleNamespace(ROLES=roles,LIGHTS={'original':{'rotated':False},'rotated':{'rotated':True}},
                       POINT_BATCH=gate23.original.g15.relight.POINT_BATCH,DIRECTION_CHUNK=gate23.original.g15.relight.DIRECTION_CHUNK),np=np)
    exec(compile(text,'sphere-fixed-oracle','exec'),namespace)
    integrate=namespace['integrate']
    def tally(key,n):
        charge('oracle_'+key,n)
    def fetch(ids,n,kind):
        z=integrate(view,{a:params for a in roles},ids['rows'],n,tracer,torch,tally)
        z['components']=np.moveaxis(z['components'],0,1)
        record(f'oracle-{c}-{kind}-{n}.npz',z)
        return z
    return reference.paired(view['pixel_indices'],fetch,roles,total,128)
