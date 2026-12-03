"""Independent references, isolated native compatibility, and held relighting."""
from pathlib import Path
from types import SimpleNamespace
import resource
import time
import numpy as np

from benchmarks import bell_practical_joint_gate23 as m
from experiments import bell_illumination_reference_gate15 as reference
from experiments import bell_joint_held_gate20 as previous
from experiments.cat_confirmation_render_gate18 import solve,validate_capture
from experiments.donut_reconstructed_geometry_v1 import save


def panel_view(f,p):
    v=m.view(f,p,58);ids=np.asarray(f['compatibility_panel']['pixel_ids'])
    ix=np.searchsorted(v['pixel_indices'],ids)
    np.testing.assert_array_equal(v['pixel_indices'][ix],ids)
    return {k:v[k][ix] for k in ('pixel_indices','position','normals','outgoing')}


def fixed_material(view,definition):
    n=view['normals'];g=np.asarray(definition['director_projection_world_vector'],float)
    axis=g-(n@g)[:,None]*n
    length=np.linalg.norm(axis,axis=1)
    t=np.cross(n,np.eye(3)[np.abs(n).argmin(1)])
    t/=np.linalg.norm(t,axis=1,keepdims=True)
    axis=np.divide(axis,length[:,None],out=t.copy(),where=length[:,None]>1e-12)
    return dict(axis=axis,widths_major_minor=np.tile(definition['widths_major_minor'],(len(n),1)),
                color=np.tile(definition['linear_color'],(len(n),1)),
                metallic=np.full((len(n),1),definition['metallic']))


def merge(old,patch,pixels):
    ids=np.r_[old['pixels'],patch['pixels']]
    m.require(len(np.unique(ids))==len(ids) and np.array_equal(np.sort(ids),pixels),'Reference coverage changed')
    order=np.argsort(ids)
    return dict(pixels=pixels,components=np.concatenate([old['components'],patch['components']],axis=1)[:,order],
                visibility=np.concatenate([old['visibility'],patch['visibility']],axis=1)[:,order],
                grids=np.concatenate([old['grids'],patch['grids']],axis=1)[:,order])


def oracle_view(f,p,c):
    labels=m.numeric(m.check(p['oracle']/f'labels/{c}.npz',f['truth_files'][f'labels/{c}.npz']))
    with np.load(m.check(p['oracle']/f'rays/{c}.npz',f['truth_files'][f'rays/{c}.npz']),allow_pickle=False) as z:
        wo=-z['directions'][labels['pixel_indices']].astype(float)
    wo/=np.linalg.norm(wo,axis=1,keepdims=True)
    return dict(position=labels['position'],normals=labels['normals'],outgoing=wo,pixel_indices=labels['pixel_indices'])


def references(f,p,torch,tracer,record,charge,r):
    from experiments.donut_relighting_gate6_v1 import integrate as base
    from types import FunctionType
    def rule(view,material,light,cap,previous_count=0):
        g=SimpleNamespace(ROLES=('truth',),POINT_BATCH=m.original.g15.relight.POINT_BATCH,
                          DIRECTION_CHUNK=m.original.g15.relight.DIRECTION_CHUNK,LIGHT=light)
        integrate=FunctionType(base.__code__,dict(base.__globals__,g=g))
        def fetch(ids,n,kind):
            with torch.no_grad():z=integrate(view,{'truth':material},ids['rows'],n,tracer,torch,charge)
            z['components']=np.moveaxis(z['components'],0,1)
            record(f"{r['case']}-{kind}-{n}.npz",z)
            return z
        return reference.paired(view['pixel_indices'],fetch,('truth',),previous_count,cap)
    v={k:a.astype(np.float64) if k!='pixel_indices' else a for k,a in panel_view(f,p).items()};r['case']='compatibility'
    state,refined,gates=rule(v,fixed_material(v,f['compatibility_panel']['material']),f['lights']['L1'],24)
    record('compatibility.npz',state);r['compatibility']=dict(refined=refined,convergence=gates)
    # A separate tracer preserves archived oracle visibility exactly.
    from raytracing import RayTracer
    ov,of=m.original.g13.g.mesh_arrays(m.check(p['oracle']/'mesh.ply',f['truth_files']['mesh.ply']))
    oracle=RayTracer(ov.astype(np.float32),of.astype(np.int32));tracer=oracle
    total=0;r['third']={}
    bounds=np.stack([ov.min(0),ov.max(0)]).astype(float)
    for c in f['splits']['held_view_nvs']:
        view=oracle_view(f,p,int(c))
        old=m.numeric(m.check(p['third']/f'third-camera-{c}.npz',f['third_files'][f'third-camera-{c}.npz']))
        old=dict(old,components=old['components'][:,:,0:1])
        missing=np.setdiff1d(view['pixel_indices'],old['pixels'],assume_unique=True)
        m.require(len(missing)==f['third_missing'][c]['count'] and
                  m.geometry.indices_hash(missing)==f['third_missing'][c]['indices_sha256'],'Third truth inventory changed')
        rows=np.searchsorted(view['pixel_indices'],missing)
        selected={k:v[rows] for k,v in view.items()}
        material=m.original.g13.g.analytic(selected['position'],selected['normals'],bounds)
        r['case']=f'third-{c}'
        patch,refined,gates=rule(selected,material,f['lights']['third'],128,total)
        total+=len(refined)
        assembled=merge(old,patch,view['pixel_indices'])
        checks=reference.convergence(assembled,('truth',))['truth']
        m.require(all(x['passed'] for x in checks.values()),'Complete third-light convergence failed')
        record(f'third-camera-{c}.npz',assembled)
        r['third'][c]=dict(missing=len(missing),refined=refined,convergence=checks)


def compatibility(f,args,p,torch,tracer,record,charge,r):
    from copy import deepcopy
    from network import field,renderer
    from scientific_variants.material_a_v1 import native_classes
    from scientific_variants.donut_tensor_shader_d8 import tensor_shader
    from scientific_variants.donut_tensor_initialization_d9 import weak_start_shader
    from scientific_variants import donut_tensor_d8 as math
    from infrastructure.material_recovery_e13_evaluation import native_tensor_default
    from infrastructure.sphere_replay import evaluation_scope
    from experiments.cat_diffuse_compatibility_gate18 import observe_draw
    from benchmarks.bell_reference_e11 import environment
    from benchmarks.neural_observation_e16 import compatibility as gate
    from experiments.bell_neural_material_e16 import state_hash
    from infrastructure.sphere_replay import evaluation_scope
    def trace(o,d):
        a,b,c=tracer.trace(o,d)
        return a,b,c.reshape(-1,1),c.reshape(-1)<10
    cls,_=native_classes(field.MCShadingNetwork,renderer.NeROMaterialRenderer,'A_corrected_core_v1',field.linear_to_srgb)
    torch.manual_seed(6033);torch.cuda.manual_seed_all(6033)
    shader=weak_start_shader(tensor_shader(cls,field.linear_to_srgb))(deepcopy(m.original.g16.SHADER),trace).cuda()
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float32,device='cuda')
    view=panel_view(f,p);params=fixed_material(view,f['compatibility_panel']['material'])
    positions,normals,outgoing=(tensor(view[k]) for k in ('position','normals','outgoing'))
    frame=math.frame(normals);widths=tensor(params['widths_major_minor'])
    q=math.chart_q(*widths.split(1,dim=1),tensor(params['axis']),frame)
    state=state_hash(shader);draws=[];direction_hashes=[]
    with evaluation_scope(shader,torch,np) as scope,torch.no_grad(),native_tensor_default(torch),shader.environment(
            lambda points,directions:environment(directions,f['lights']['L1']),'gate23-isolated-compatibility'):
        for draw in range(32):
            torch.manual_seed(900000+draw);torch.cuda.manual_seed_all(900000+draw)
            charge('shader_calls',1);charge('shadow_rays',24*1536)
            z=observe_draw(shader,normals,draw,True,
                lambda:shader.shade_tensor(positions,normals,outgoing,q,frame,tensor(params['color']),
                                           tensor(params['metallic']),900000+draw,False),torch,0)
            draws.append(z['components']);direction_hashes.append(z['direction_sha256'])
    m.require(scope['RNG_and_modes_restored'] and state_hash(shader)==state,'Compatibility altered numerical state')
    ref=m.numeric(m.check(p['reference']/'compatibility.npz',
                         m.read(p['reference']/'receipt.json')['outputs']['compatibility.npz']))
    array=np.stack(draws)
    g=gate(array[:,:,2],ref['components'][1,:,0,2],abs(ref['components'][1,:,0,2]-ref['components'][0,:,0,2]),.001,.02)
    record('native-components.npz',dict(pixel_indices=view['pixel_indices'],components=array,direction_hashes=np.stack(direction_hashes)))
    r.update(gate=g,scope=scope)
    m.require(g['passed'] and g['precision_adequate'],'Isolated compatibility or precision gate failed')
    public=dict(m.identity(f,args,'compatibility'),gate=g,work=f['compatibility_work'],
                diffuse_witness=dict(policy='rotated_azimuth_v1',RNG_and_modes_restored=True,
                    seed_diffuse=list(range(1900000,1900032)),seed_specular=list(range(900000,900032)),
                    radial_strata_randomized=False),reference_receipt=m.item(p['reference']/'receipt.json'))
    return public


def held_integrate(view,fields,defined,rows,grid,tracer,learned,torch,charge):
    from benchmarks.bell_reference_e11 import basis,environment
    from experiments.bell_quadrature_e11e import midpoint_grid,query_visibility,weighted_components
    from experiments.bell_highlight_pilot_e11d import kernel_axes
    local,weight=midpoint_grid(grid)
    values=np.zeros((5,len(rows),3,3));count=np.zeros(len(rows),np.int64)
    tns=lambda x:torch.from_numpy(np.ascontiguousarray(x,dtype=np.float64)).cuda()
    for begin in range(0,len(rows),m.original.g15.relight.POINT_BATCH):
        end=min(begin+m.original.g15.relight.POINT_BATCH,len(rows));ids=rows[begin:end]
        p,n,wo=(tns(view[k][ids]) for k in ('position','normals','outgoing'));t,b=basis(n)
        rgb=torch.zeros((5,len(ids),2,3),dtype=torch.float64,device='cuda')
        for start in range(0,len(local),m.original.g15.relight.DIRECTION_CHUNK):
            loc=tns(local[start:start+m.original.g15.relight.DIRECTION_CHUNK])
            wi=loc[None,:,0,None]*t[:,None]+loc[None,:,1,None]*b[:,None]+loc[None,:,2,None]*n[:,None]
            cost=len(ids)*len(loc);charge('shadow_directions',cost)
            visible,_=query_visibility(torch,tracer,p,wi);count[begin:end]+=visible.sum(1).cpu().numpy()
            cosine=(wi*n[:,None]).sum(-1)
            charge('analytic_environment_point_directions',2*cost)
            light={k:environment(wi,held_integrate.lights[k]) for k in ('L1','third')}
            light['estimated']=torch.zeros_like(wi);charge('learned_environment_point_directions',int(visible.sum()))
            if visible.any():light['estimated'][visible]=learned(wi[visible]).to(torch.float64)
            for name,routes in (('recovered',((0,'estimated'),(1,'L1'),(2,'third'))),('true',((3,'L1'),(4,'third')))):
                selection=np.flatnonzero(defined[name][ids]);where=torch.as_tensor(selection,device='cuda')
                if not len(selection):continue
                actual=ids[selection];params=dict(n=n[where],**{dest:tns(fields[name][key][actual]) for dest,key in
                    (('axis','axis'),('widths','widths_major_minor'),('color','color'),('metallic','metallic'))})
                charge('BRDF_point_directions',len(actual)*len(loc))
                fd,fs=kernel_axes(torch,wi[where],wo[where],params)
                for role,key in routes:
                    charge('component_point_directions',len(actual)*len(loc))
                    rgb[role,where]+=weighted_components(torch,fd,fs,light[key][where],cosine[where],visible[where],weight)
        values[:,begin:end,:2]=rgb.cpu().numpy()
    values[:,:,2]=values[:,:,0]+values[:,:,1]
    return dict(pixels=view['pixel_indices'][rows],grid=np.array(grid),components=np.moveaxis(values,0,1),visibility=count)


def held(f,args,p,torch,tracer,record,charge,r):
    from network import field
    from experiments.bell_tensor_held_gate16 import material
    from experiments import analyze_bell_practical_joint_gate23 as analysis
    root=p['endpoint'];receipt=analysis.training_receipt(f,args,root,check_files=True)
    r['endpoint_receipt']=m.item(root/'recovery.json')
    model=previous.directional_model(previous.endpoint_light(root,receipt),field,torch,'cuda')
    r['light_reload']=previous.validate_reloaded_map(root,receipt,model,torch)
    held_integrate.lights=f['lights'];total=0;r['views']={}
    for c in f['splits']['held_view_nvs']:
        view=m.view(f,p,int(c))
        truth,valid,_=analysis.truth(f,p,int(c),view)
        recovered=material(root,receipt['outputs'],int(c),view,True)
        # Undefined truth is never evaluated by the kernel.
        fields=dict(recovered=recovered,true={k:truth[k] for k in ('axis','widths_major_minor','color','metallic')})
        defined=dict(recovered=np.ones(len(valid),bool),true=valid)
        def fetch(ids,n,kind):
            z=held_integrate(view,fields,defined,ids['rows'],n,tracer,model,torch,charge)
            record(f'{c}-{kind}-{n}.npz',z);return z
        state,refined,gates=solve(view['pixel_indices'],fetch,m.ROLES,total,128)
        total+=len(refined)
        record(f'camera-{c}.npz',state)
        r['views'][c]=dict(refined=refined,convergence=gates,receiving_truth_defined=int(valid.sum()))
        record(f'camera-{c}-support.npz',dict(pixels=view['pixel_indices'],true_defined=valid))


def execute(f,args,p,phase):
    import torch
    from benchmarks.generate_bell_e11 import run_with_cleanup
    from infrastructure.stage_sources import activate,PINS
    from infrastructure.verified_ray_backend import load
    from unittest.mock import patch
    reference.validate_runtime((args.authorization,*p.values()))
    out=Path('/outputs')/phase;out.mkdir()
    limits=f[phase+'_work'];counters=dict.fromkeys(limits,0);files={};written=0;started=time.monotonic()
    r=dict(m.identity(f,args,phase),status='incomplete',cleanup_verified=False,outputs=files,counters=counters,
           optimizer_returns=0,checkpoint_loads=0,primary_rays=0)
    def record(name,values):
        nonlocal written
        save(out/name,values);files[name]=m.item(out/name);written+=files[name]['bytes']
        m.require(written<f['resources'][phase+'_bytes'],'Output cap')
    def charge(key,count):
        counters[key]+=count
        m.require(counters[key]<=limits[key] and time.monotonic()-started<f['resources'][phase+'_seconds']-60,'Work/time cap')
    def forbidden_load(*a,**k):raise ValueError('No checkpoint loading in Gate 23 rendering phases')
    try:
        m.require(torch.__version__=='1.8.1+cu111' and torch.cuda.device_count()==1 and
                  torch.cuda.get_device_name(0)=='NVIDIA A100 80GB PCIe','Frozen runtime')
        torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.25)
        r['backend']=load('predicate_fp64',f['image']);m.require(r['backend']==f['backend'],'Backend differs')
        if phase!='compatibility':
            from experiments.bell_quadrature_e11e import controls
            r['quadrature_controls']=controls()
            m.require(r['quadrature_controls']['status']=='pass','Independent quadrature controls failed')
        activate('material',PINS['material'])
        from raytracing import RayTracer
        v,t=m.original.g13.g.mesh_arrays(m.check(p['data']/'mesh.ply',f['data_files']['mesh.ply']))
        tracer=RayTracer(v.astype(np.float32),t.astype(np.int32))
        def work():
            if phase=='reference':references(f,p,torch,tracer,record,charge,r)
            elif phase=='compatibility':
                public=compatibility(f,args,p,torch,tracer,record,charge,r)
                m.write(out/'public-admission.json',public);files['public-admission.json']=m.item(out/'public-admission.json')
                m.write(out/'public-identity.json',files['public-admission.json'])
                files['public-identity.json']=m.item(out/'public-identity.json')
            else:
                with torch.no_grad():held(f,args,p,torch,tracer,record,charge,r)
        with patch.object(torch,'load',forbidden_load):run_with_cleanup(work,torch)
        r.update(status='complete',cleanup_verified=True)
    except BaseException as exc:r.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        r.update(elapsed_seconds=time.monotonic()-started,peak_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        m.write(out/'receipt.json',r)
