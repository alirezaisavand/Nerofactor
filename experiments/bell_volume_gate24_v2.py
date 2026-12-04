"""Calibrated camera boundary for the frozen Gate 24 four-case diagnostic."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_volume_gate24 as b
from experiments import bell_volume_gate24 as v1
from experiments import report_bell_volume_gate24 as report
from experiments.bell_geometry_gate11_evaluate import camera_prefix_cpu, cuda_factories
from scientific_variants.geometry_tensor_ide_v1 import bind_method

PROTOCOL = 'bell-volume-diagnostic-gate24-v2'
FREEZE = 'docs/protocols/BELL_VOLUME_DIAGNOSTIC_GATE24_V2.freeze.json'
PARENT_FREEZE = '93646c45db4ee64cdd007ada7da42726992a1616b9e0e1134e21b17c8c3dcea1'
TOL = 2e-6
NAMES = ('origins', 'directions', 'near', 'far', 'human_poses')

# Move the helper's finite-value check to the durable witness boundary. The
# source camera methods, slice, defaults and CPU device checks are unchanged.
cpu_prefix = bind_method(camera_prefix_cpu, [
    ("all(value.device.type=='cpu' and bool(torch.isfinite(value).all()) for value in values)",
     "all(value.device.type=='cpu' for value in values)")
])


def plan(sha):
    b.require(b.digest(b.ROOT/FREEZE)==sha,'Foreign corrected diagnostic freeze')
    f=b.read(b.ROOT/FREEZE)
    b.require(f['protocol']==PROTOCOL and f['parent_freeze_sha256']==PARENT_FREEZE and
              f['camera_tolerance']==TOL,'Unexpected corrected diagnostic')
    for name,identity in f['sources'].items():
        b.check(b.ROOT/name,identity)
    prior=b.plan(PARENT_FREEZE)
    b.require(f['output']!=prior['output'],'Fresh corrected output required')
    return dict(prior,**f,failed_output=prior['output'])


def host_inputs(f):
    b.host_inputs(f)
    for name,identity in f['failure_artifacts'].items():
        b.check(Path(f['failed_output'])/name,identity)


def authorization(f,args):
    return dict(b.authorization(f,args),protocol=PROTOCOL)


def approval(f,args,path):
    b.require(path.resolve()==path and b.digest(path)==args.authorization_sha256 and
              b.read(path)==authorization(f,args),'Exact corrected four-case approval required')


def camera_stats(arrays,route):
    result={}
    for key,name in (('origin','origins'),('direction','directions')):
        value,ref=arrays[f'{route}_{name}'],arrays[f'archived_{name}']
        valid=value.shape==ref.shape and np.isfinite(value).all() and np.isfinite(ref).all()
        result[key]=float(np.max(np.abs(value.astype(np.float64)-ref))) if valid else None
    errors_pass=all(value is not None and value<=TOL for value in result.values())
    result['passed']=bool(errors_pass and all(np.isfinite(arrays[f'{route}_{key}']).all() for key in NAMES))
    return result


def camera_witness(net,info,pixels,ref,torch,out,receipt):
    cpu,batch,poses=cpu_prefix(net,info,pixels,torch)
    arrays=dict(pixels=pixels,archived_origins=ref['origins'][pixels],archived_directions=ref['directions'][pixels])
    errors={}
    settings=torch.backends.cuda.matmul
    entry=settings.allow_tf32

    def record(route,values):
        for name,value in zip(NAMES,values):
            arrays[f'{route}_{name}']=value.detach().cpu().numpy().copy()
        errors[route]=camera_stats(arrays,route)

    record('cpu',cpu)
    try:
        adopted=tuple(value.cuda() for value in cpu)
        record('adopted',adopted)
        with cuda_factories(torch):
            gpu_batch={key:value.cuda() for key,value in batch.items()}
            gpu_poses=poses.float().cuda()
            record('default_cuda',net._process_ray_batch(gpu_batch,gpu_poses))
            if entry and not errors['default_cuda']['passed']:
                settings.allow_tf32=False
                record('cuda_tf32_disabled',net._process_ray_batch(gpu_batch,gpu_poses))
    finally:
        settings.allow_tf32=entry
        capture=out/'camera-witness.npz'
        v1.save(capture,arrays)
        evidence=dict(capture=b.item(capture),ray_errors=errors,tolerance=TOL,
                      matmul_allow_tf32_before=entry,matmul_allow_tf32_after=settings.allow_tf32,
                      adopted_route='cpu_then_cuda_transfer')
        b.write(out/'camera-witness.json',evidence)
        receipt['camera_witness']=b.item(out/'camera-witness.json')

    b.require(settings.allow_tf32==entry,'Camera probe did not restore renderer arithmetic')
    b.require(errors['cpu']['passed'] and errors['adopted']['passed'],
              'Calibrated CPU or transferred rays differ from archive')
    b.require(all(np.array_equal(arrays[f'cpu_{k}'],arrays[f'adopted_{k}']) for k in NAMES),
              'CUDA transfer changed calibrated camera tensors')
    return adopted


OLD_CAMERA = """                    values,batch,poses=camera_prefix_cpu(net,info,pixels,torch)
                    record['cpu_ray_error']=checked_rays(values,ref,pixels)
                    with cuda_factories(torch):
                        values=net._process_ray_batch({k:v.cuda() for k,v in batch.items()},poses.float().cuda())
                        record['native_ray_error']=checked_rays(values,ref,pixels)
"""
NEW_CAMERA = """                    values=camera_witness(net,info,pixels,ref,torch,out,record)
                    with cuda_factories(torch):
"""


def bound_native():
    return bind_method(v1.native, [
        ('record=dict(protocol=b.PROTOCOL,','record=dict(protocol=f["protocol"],'),
        (OLD_CAMERA,NEW_CAMERA)
    ],camera_witness=camera_witness)


def verify_camera(out,receipt,ref,pixels,capture):
    evidence=b.read(b.check(out/'camera-witness.json',receipt['camera_witness']))
    arrays=report.numeric(b.check(out/'camera-witness.npz',evidence['capture']))
    np.testing.assert_array_equal(arrays['pixels'],pixels)
    for key in ('origins','directions'):
        np.testing.assert_array_equal(arrays[f'archived_{key}'],ref[key][pixels])
        np.testing.assert_array_equal(arrays[f'adopted_{key}'],capture[key])
    for key in NAMES:
        np.testing.assert_array_equal(arrays[f'adopted_{key}'],arrays[f'cpu_{key}'])
    entry=receipt['runtime']['matmul_allow_tf32']
    routes=['cpu','adopted','default_cuda']
    if entry and not camera_stats(arrays,'default_cuda')['passed']:
        routes.append('cuda_tf32_disabled')
    errors={route:camera_stats(arrays,route) for route in routes}
    b.require(set(arrays)=={'pixels','archived_origins','archived_directions'} |
              {f'{route}_{key}' for route in routes for key in NAMES} and
              evidence['matmul_allow_tf32_before']==evidence['matmul_allow_tf32_after']==entry and
              evidence['tolerance']==TOL and evidence['adopted_route']=='cpu_then_cuda_transfer' and
              evidence['ray_errors']==errors and errors['cpu']['passed'] and errors['adopted']['passed'],
              'Invalid calibrated camera witness')
    return evidence


def bound_verify():
    return bind_method(report.verify, [
        ('    b.host_inputs(f)', '    host_inputs(f)'),
        ("r['protocol']==b.PROTOCOL","r['protocol']==f['protocol']"),
        ('        d=depth_mechanisms(a)','        camera=verify_camera(out,r,ref,pixels,a)\n        d=depth_mechanisms(a)'),
        ('tables[name]=dict(summary=', 'tables[name]=dict(camera_witness=camera,summary='),
        ('dict(protocol=b.PROTOCOL,','dict(protocol=f["protocol"],')
    ],verify_camera=verify_camera,host_inputs=host_inputs)


def main():
    entry=bind_method(v1.main, [
        ('f=b.plan(args.freeze_sha256)','f=plan(args.freeze_sha256)'),
        ('b.approval(f,args,auth)','approval(f,args,auth)'),
        ('b.host_inputs(f)','host_inputs(f)'),
        ('        from experiments.report_bell_volume_gate24 import verify\n','')
    ],plan=plan,approval=approval,host_inputs=host_inputs,native=bound_native(),verify=bound_verify())
    entry()


if __name__=='__main__':
    main()
