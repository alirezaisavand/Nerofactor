"""Reuse the Cat batch with the correct independent silhouette witness."""
import inspect
from pathlib import Path
import signal
import sys
from textwrap import dedent
from types import FunctionType,SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import cat_confirmation_gate18_v2 as m
from experiments import analyze_cat_confirmation_gate18 as offline
from experiments import cat_confirmation_gate18 as entry
from experiments import cat_confirmation_render_gate18 as native
from experiments import train_cat_confirmation_gate18 as training
from experiments.bell_tensor_gate16_v2 import replace


def bind(function,**bindings):
    return FunctionType(function.__code__,dict(function.__globals__,m=m,**bindings))


def overlay(function,edits,**bindings):
    text=replace(dedent(inspect.getsource(function)),edits)
    scope=dict(function.__globals__,m=m,**bindings)
    exec(compile(text,'cat-gate18-v2-'+function.__name__,'exec'),scope)
    return scope[function.__name__]


def calibration(p):
    z=m.numeric(p['failed_v1']/'reference/calibration.npz')
    np.testing.assert_array_equal(z['camera'],m.PANEL)
    m.require(z['pose'].shape==(len(m.PANEL),3,4) and z['K'].shape==(len(m.PANEL),3,3)
              and z['pose'].dtype==z['K'].dtype==np.float32,'Archived Cat calibration schema differs')
    return z['pose'],z['K']


def capture_ray(torch,tracer,pose,k,p,camera,charge):
    if camera==0:
        z=m.numeric(p['failed_v1']/'reference/rays-0.npz')
        np.testing.assert_array_equal(z.pop('historical_mask'),native.source_mask(camera,p))
        charge('reused_primary_rays',len(z['hit']))
        return z
    o,d=native.primary(torch,pose,k)
    charge('primary_rays',len(d))
    pos,raw,dep=tracer.trace(o.cuda(),d.cuda())
    normals=-torch.nn.functional.normalize(raw,dim=-1)
    depth=dep.cpu().numpy().reshape(-1)
    return dict(origins=o.numpy(),directions=d.numpy(),positions=pos.cpu().numpy(),raw_normals=raw.cpu().numpy(),
                normals=normals.cpu().numpy(),depth=depth,hit=depth<10)


def geometry_checks(camera,ray,pose,k,depth_mask,limit):
    stats=native.geometry_checks(camera,ray,pose,k,depth_mask,limit)
    historical=ray['historical_mask']
    hit=ray['hit']
    stats['depth_only']=stats.pop('historical_mask_only')
    stats['depth_foreground_pixels']=stats.pop('historical_mask_pixels')
    stats['historical_mask_pixels']=int(historical.sum())
    stats['historical_mask_only']=int((historical&~hit).sum())
    stats['mesh_only_vs_historical_mask']=int((hit&~historical).sum())
    stats['historical_mask_iou']=float((hit&historical).sum()/(hit|historical).sum())
    return stats


def build_views():
    return overlay(native.build_views,(
        ("pose,k=calibrations([p['cameras']/f'{c}-camera.pkl' for c in m.PANEL])",'pose,k=calibration(p)'),
        ('''        o,d=primary(torch,pose[i],k[i])
        charge('primary_rays',len(d))
        pos,raw,dep=tracer.trace(o.cuda(),d.cuda())
        normals=-torch.nn.functional.normalize(raw,dim=-1)
        ray=dict(origins=o.numpy(),directions=d.numpy(),positions=pos.cpu().numpy(),raw_normals=raw.cpu().numpy(),
                 normals=normals.cpu().numpy(),depth=dep.cpu().numpy().reshape(-1),hit=dep.cpu().numpy().reshape(-1)<10)''',
         '        ray=capture_ray(torch,tracer,pose[i],k[i],p,c,charge)'),
        ('        mask=source_mask(c,p)',"        mask=m.depth_mask(c,p)\n        ray['historical_mask']=source_mask(c,p)"),
        ("record(f'rays-{c}.npz',dict(ray,historical_mask=mask))","record(f'rays-{c}.npz',dict(ray,depth_foreground_mask=mask))"),
        ('''        n=torch.nn.functional.normalize(normals[ids].double(),dim=-1)
        outgoing=torch.nn.functional.normalize(-d[ids].cuda().double(),dim=-1)
        point=pos[ids].double()''',
         '''        n=torch.nn.functional.normalize(torch.from_numpy(ray['normals'][ids]).cuda().double(),dim=-1)
        outgoing=torch.nn.functional.normalize(-torch.from_numpy(ray['directions'][ids]).cuda().double(),dim=-1)
        point=torch.from_numpy(ray['positions'][ids]).cuda().double()'''),
    ),calibration=calibration,capture_ray=capture_ray,geometry_checks=geometry_checks)


def rendering():
    return overlay(native.rendering,(("r['camera_numeric_decodes']=len(m.PANEL)","r['camera_numeric_decodes']=0"),),
                   build_views=build_views(),identity_of_receipt=bind(native.identity_of_receipt))


def check_saved_geometry(root,ray,p,camera):
    np.testing.assert_array_equal(ray['depth_foreground_mask'],m.depth_mask(camera,p))
    np.testing.assert_array_equal(ray['historical_mask'],native.source_mask(camera,p))
    if camera==0:
        old=m.numeric(p['failed_v1']/'reference/rays-0.npz')
        for name,a in old.items():
            np.testing.assert_array_equal(a,ray[name])
        saved=m.numeric(p['failed_v1']/'reference/calibration.npz')
        new=m.numeric(root/'calibration.npz')
        for name,a in saved.items():
            np.testing.assert_array_equal(a,new[name])


def verify_render():
    return overlay(offline.verify_render,(
        ("r['camera_numeric_decodes']==len(m.PANEL)","r['camera_numeric_decodes']==0"),
        ("np.testing.assert_array_equal(ray['historical_mask'],source_mask(c,p))",'check_saved_geometry(root,ray,p,c)'),
        ("cal['K'][i],ray['historical_mask'],","cal['K'][i],ray['depth_foreground_mask'],"),
        ("work.update(primary_rays=m.SIZE**2*len(m.PANEL),cpu_ray_checks_max=8*len(m.PANEL),maximum_reference_points=obs)",
         "work.update(primary_rays=m.SIZE**2*(len(m.PANEL)-1),reused_primary_rays=m.SIZE**2,\n"
         "                        cpu_ray_checks_max=8*len(m.PANEL),maximum_reference_points=obs)"),
    ),geometry_checks=geometry_checks,check_saved_geometry=check_saved_geometry)


def admitted_reference(f,args,root,verification):
    return bind(offline.admitted_reference)(f,args,root,verification)


def acquisition_method(function):
    return overlay(function,(("    from experiments.analyze_cat_confirmation_gate18 import admitted_reference\n",''),),
                   admitted_reference=admitted_reference)


class Acquisition(training.Acquisition):
    freeze=staticmethod(m.freeze)
    ADMISSION=m.PROTOCOL+'-conditional-reference'
    runtime=acquisition_method(training.Acquisition.runtime)
    dataset=acquisition_method(training.Acquisition.dataset)


def main():
    verify=verify_render()
    verify_training=bind(offline.verify_training)
    analysis=SimpleNamespace(verify_render=verify,admitted_reference=admitted_reference,
        reference_admission=bind(offline.reference_admission,verify_render=verify),verify_training=verify_training,
        analyze=bind(offline.analyze,admitted_reference=admitted_reference,verify_training=verify_training,
                     verify_render=verify))
    run=overlay(entry.main,(("            from experiments.train_cat_confirmation_gate18 import train\n",''),),
                analysis=analysis,rendering=rendering(),endpoint_roots=bind(entry.endpoint_roots),
                train=bind(training.train,Acquisition=Acquisition))
    run()


if __name__=='__main__':
    from experiments.donut_reconstructed_geometry_v1 import interrupted
    signal.signal(signal.SIGTERM,interrupted)
    main()
