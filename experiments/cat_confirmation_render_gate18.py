"""Cat geometry gates and shared independent reference/endpoint integration."""
from pathlib import Path
from types import FunctionType
import resource
import time

import numpy as np

from audits.bell_calibration_e11 import calibrations,rays
from benchmarks import cat_confirmation_gate18 as m
from benchmarks.bell_e11 import geometry_gate,verify_labels
from benchmarks.donut_recovery_v1 import numeric
from benchmarks.donut_heterogeneous_training_v1 import gap
from benchmarks.generate_bell_e11 import cpu_checks,labels,primary,run_with_cleanup
from experiments import bell_illumination_reference_gate15 as reference
from experiments.bell_tensor_held_gate16 import make_integrator,material
from experiments.donut_reconstructed_geometry_v1 import save


def validate_capture(z,pixels,grid,count):
    m.require(z['components'].shape==(len(pixels),count,3,3),'Wrong Cat component axes')
    for i in range(0,count,2):
        values=z['components'][:,i:i+2]
        reference.validate_capture(dict(z,components=values),pixels,grid,values.shape[1])


def solve(pixels,fetch,roles,total,limit):
    replay=FunctionType(reference.paired.__code__,dict(reference.paired.__globals__,validate_capture=validate_capture))
    return replay(pixels,fetch,roles,total,limit)


def source_mask(camera,p):
    from PIL import Image
    with Image.open(p['cameras']/f'masks_train/{camera}.png') as image:
        raster=np.asarray(image)
    m.require(raster.shape==(800,800) and raster.dtype==np.uint8,'Cat source mask format differs')
    index=np.floor((np.arange(m.SIZE)+.5)*800/m.SIZE).astype(int)
    return (raster[np.ix_(index,index)]>127).ravel()


def geometry_checks(camera,ray,pose,k,expected,limit):
    o,d=rays(pose,k,m.SIZE,m.SIZE)
    error=float(max(abs(o-ray['origins']).max(),abs(d-ray['directions']).max()))
    counts=(int((ray['hit']&~expected).sum()),int((expected&~ray['hit']).sum()))
    stats=geometry_gate(*(ray[key] for key in ('origins','directions','positions','raw_normals','normals','depth','hit')),
                        expected,pose,k)
    m.require(stats['passed'] and error<=2e-6 and 24<=stats['hits']<=limit,
              f'Cat camera {camera} geometry, normal, or silhouette gate failed: {stats}')
    return dict(stats,independent_ray_error=error,mesh_only=counts[0],historical_mask_only=counts[1],
                historical_mask_pixels=int(expected.sum()),nonpositive_facing=0)


def build_views(torch,tracer,v,faces,p,inv,record,charge,report):
    pose,k=calibrations([p['cameras']/f'{c}-camera.pkl' for c in m.PANEL])
    record('calibration.npz',dict(pose=pose,K=k,camera=np.array(m.PANEL)))
    centers=-np.einsum('nki,nk->ni',pose[:,:,:3].astype(float),pose[:,:,3].astype(float))
    unit=centers/np.linalg.norm(centers,axis=1,keepdims=True)
    pair=np.degrees(np.arccos(np.clip(unit@unit.T,-1,1)))
    lo,hi=np.triu_indices(len(m.SPLITS['fitting']),1)
    report['fitting_camera_angle_degrees']=dict(minimum=float(pair[lo,hi].min()),maximum=float(pair[lo,hi].max()))
    bounds=torch.from_numpy(np.stack([v.min(0),v.max(0)]).astype(np.float64)).cuda()
    views={}
    for i,c in enumerate(m.PANEL):
        o,d=primary(torch,pose[i],k[i])
        charge('primary_rays',len(d))
        pos,raw,dep=tracer.trace(o.cuda(),d.cuda())
        normals=-torch.nn.functional.normalize(raw,dim=-1)
        ray=dict(origins=o.numpy(),directions=d.numpy(),positions=pos.cpu().numpy(),raw_normals=raw.cpu().numpy(),
                 normals=normals.cpu().numpy(),depth=dep.cpu().numpy().reshape(-1),hit=dep.cpu().numpy().reshape(-1)<10)
        ids=np.flatnonzero(ray['hit'])
        mask=source_mask(c,p)
        for key in ('positions','raw_normals','normals'):
            ray[key][~ray['hit']]=0
        record(f'rays-{c}.npz',dict(ray,historical_mask=mask))
        gauge=geometry_checks(c,ray,pose[i],k[i],mask,inv['selected'][str(c)]['maximum_hits_under_IoU'])
        charge('cpu_ray_checks_max',8)
        witness=cpu_checks(ray['origins'],ray['directions'],ray,v,faces)
        n=torch.nn.functional.normalize(normals[ids].double(),dim=-1)
        outgoing=torch.nn.functional.normalize(-d[ids].cuda().double(),dim=-1)
        point=pos[ids].double()
        _,native=labels(torch,point,n,bounds)
        truth={key:val.cpu().numpy() for key,val in native.items()}
        truth['orientation_eligible']=truth['orientation_defined']&(gap(truth['widths_major_minor'])>=.1)
        field=verify_labels(point.cpu().numpy(),n.cpu().numpy(),bounds.cpu().numpy(),truth)
        theta=np.where(truth['orientation_defined'],truth['theta_major'],0)
        direction=truth['T']*np.cos(theta[:,None])+truth['B']*np.sin(theta[:,None])
        truth['theta_major']=theta
        truth['rotation_double']=np.stack((np.cos(2*theta),np.sin(2*theta)),-1)
        views[c]=dict(truth,pixel_indices=ids,hit_mask=ray['hit'].reshape(m.SIZE,m.SIZE),
                      position=point.cpu().numpy(),normals=n.cpu().numpy(),outgoing=outgoing.cpu().numpy(),axis=direction)
        report['geometry'][str(c)]=dict(gauge,cpu_witnesses=witness,labels=field)
    m.require(sum(w['cpu_hit'] for v in report['geometry'].values() for w in v['cpu_witnesses'])>=16,
              'Too few independent Cat hits checked')
    return views


def identity_of_receipt(args,phase):
    return dict(commit=args.commit,freeze_sha256=args.freeze_sha256,authorization_sha256=args.authorization_sha256,
                protocol=m.PROTOCOL,phase=phase)


def rendering(f,args,p,out,phase,reference_root=None,endpoint_roots=None):
    import torch
    from experiments.bell_quadrature_e11e import controls
    from infrastructure.stage_sources import activate,PINS
    from infrastructure.verified_ray_backend import load

    is_ref=phase=='reference'
    resources=f['resources']
    limits={'L1':f['reference_work']} if is_ref else f['held_work']
    roles={'L1':('truth',)} if is_ref else m.ROLES
    cameras=m.PANEL if is_ref else m.HELD
    inner=resources['reference_inner_seconds' if is_ref else 'held_inner_seconds']
    maximum=resources['reference_output_bytes' if is_ref else 'held_output_bytes']
    out.mkdir()
    r=dict(identity_of_receipt(args,phase),status='incomplete',cleanup_verified=False,outputs={},views={},geometry={},
           counters={light:dict.fromkeys(limit,0) for light,limit in limits.items()},optimizer_returns=0,checkpoint_loads=0)
    started=time.monotonic()
    written=0
    light='L1'

    def record(name,arrays):
        nonlocal written
        path=out/name
        save(path,arrays)
        r['outputs'][name]=m.item(path)
        written+=r['outputs'][name]['bytes']
        m.require(written<maximum,'Cat phase output limit')

    def charge(key,count):
        ledger=r['counters'][light]
        m.require(time.monotonic()-started<inner and ledger[key]+count<=limits[light][key],f'Cat work/time cap {key}')
        ledger[key]+=count

    def integrated_charge(key,count):
        if key=='independent_shadow_directions':
            charge('shadow_directions',count)
            charge('environment_point_directions',count)
        else:
            m.require(key=='independent_BRDF_point_directions','Unknown integration counter')
            charge('BRDF_point_directions',count)

    def work():
        nonlocal light
        torch.set_num_threads(resources['cpu_threads'])
        torch.cuda.set_per_process_memory_fraction(resources['cuda_allocator_fraction'])
        r.update(backend=load('predicate_fp64',f['image']),quadrature_controls=controls())
        m.require(r['backend']==f['backend'],'Cat visibility backend differs')
        activate('material',PINS['material'])
        from raytracing import RayTracer
        vertices,faces=m.geometry(f,p['mesh'])
        tracer=RayTracer(vertices.astype(np.float32),faces.astype(np.int32))
        if is_ref:
            inv=m.ensure_inputs(f,p)
            with torch.no_grad():
                views=build_views(torch,tracer,vertices,faces,p,inv,record,charge,r)
            r['camera_numeric_decodes']=len(m.PANEL)
        else:
            views=m.dataset(reference_root)
        refined_limit=m.REFERENCE_REFINE if is_ref else m.HELD_REFINE
        for light,fields in roles.items():
            total=0
            obs=0
            r['views'][light]={}
            integrate=make_integrator(fields,f['lights'][light])
            for c in cameras:
                print(f'Cat {phase} {light} camera {c}',flush=True)
                view=views[c]
                pixels=view['pixel_indices']
                obs+=len(pixels)
                estimated={a:material(*endpoint_roots[a],c,view,a in m.TENSOR) for a in fields if a!='truth'}
                if 'truth' in fields:
                    estimated['truth']={k:view[k] for k in ('widths_major_minor','axis','color','metallic')}

                def fetch(ids,grid,kind):
                    with torch.no_grad():
                        z=integrate(view,estimated,ids['rows'],grid,tracer,torch,integrated_charge)
                    z['components']=np.moveaxis(z['components'],0,1)
                    validate_capture(z,ids['pixels'],grid,len(fields))
                    if not is_ref and kind=='base':
                        prev=numeric(reference_root/f'L1-{c}-base-{grid}.npz')
                        np.testing.assert_array_equal(z['visibility'],prev['visibility'])
                    record(f'{light}-{c}-{kind}-{grid}.npz',z)
                    return z

                state,changed,gates=solve(pixels,fetch,fields,total,refined_limit)
                total+=len(changed)
                r['views'][light][str(c)]=dict(points=len(pixels),refined_pixels=changed,convergence=gates)
                if is_ref:
                    record(f'view-{c}.npz',dict(view,**state))
                else:
                    record(f'{light}-camera-{c}.npz',state)
            expected=m.g16.g15.angular_work(obs,total,len(fields))
            m.require(all(r['counters'][light][k]==v for k,v in expected.items()),'Cat angular work differs')
            if is_ref:
                r['counters'][light]['maximum_reference_points']=obs
    try:
        m.require(torch.__version__=='1.8.1+cu111' and torch.version.cuda=='11.1' and torch.cuda.device_count()==1
                  and not torch._C._GLIBCXX_USE_CXX11_ABI and 'A100' in torch.cuda.get_device_name(0),
                  'Frozen Cat runtime differs')
        run_with_cleanup(work,torch)
        r.update(status='complete',cleanup_verified=True)
    except BaseException as exc:
        r.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        r.update(elapsed_seconds=time.monotonic()-started,host_peak_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                 cuda_peak_bytes=torch.cuda.max_memory_allocated())
        m.write(out/'receipt.json',r)
        m.require(written+(out/'receipt.json').stat().st_size<maximum,'Cat final phase output limit')
