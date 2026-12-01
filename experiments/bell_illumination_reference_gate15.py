"""Bounded independent rotated-L2 references and held endpoint rendering."""
import argparse
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import FunctionType, SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_illumination_gate15 as m
from benchmarks.donut_recovery_v1 import numeric
from experiments.donut_reconstructed_geometry_v1 import save, interrupted


def validate_runtime(inputs):
    m.require(os.getuid()!=0 and all(os.statvfs(path).f_flag&os.ST_RDONLY
                                    for path in (Path('/'),m.ROOT,*inputs))
              and {line.split(':')[0].strip() for line in Path('/proc/net/dev').read_text().splitlines()[2:]}=={'lo'},
              'Fresh non-root networkless runtime with read-only inputs required')


def convergence(state, roles):
    return {role:{component:m.relight.convergence(state['components'][1,:,i,j],state['components'][0,:,i,j])
                  for j,component in enumerate(m.relight.COMPONENTS)} for i,role in enumerate(roles)}


def validate_capture(z, pixels, grid, role_count):
    m.require(z['components'].shape==(len(pixels),role_count,3,3), 'Incorrect reference role/pixel axes')
    # Stage-specific role count. Delegate all other checks to the accepted validator.
    values = np.repeat(z['components'],2,axis=1) if role_count==1 else z['components']
    m.relight.validate_capture(dict(z,components=values),pixels,grid)


def paired(pixels, fetch, roles, previous, maximum):
    g = m.parent.g
    choose = FunctionType(g.choose.__code__,dict(g.choose.__globals__,ARMS=roles,KINDS=('primary',)))
    solver = FunctionType(g.paired.__code__,dict(g.paired.__globals__,choose=choose,
                            MAX_VIEW=m.MAX_VIEW,MAX_TOTAL=maximum))

    def role_fetch(role, ids, grid, kind):
        z = fetch(ids,grid,kind)
        validate_capture(z,ids['pixels'],grid,len(roles))
        return z

    # Choose for all materials together, fetch visibility and grids only once.
    def shared_choose(states, done):
        state = states['oracle']
        return choose({name:dict(state,components=state['components'][:,:,i:i+1])
                       for i,name in enumerate(roles)},done)

    solver = FunctionType(solver.__code__,dict(solver.__globals__,choose=shared_choose))
    states,refined = solver(dict(oracle=dict(pixels=pixels,rows=np.arange(len(pixels)))),role_fetch,previous)
    state = states['oracle']
    gates = convergence(state,roles)
    m.require(all(x['passed'] for row in gates.values() for x in row.values()),
              'Mandatory component-level quadrature convergence failed')
    return state,refined,gates


def archived_held(p, view, camera):
    z = numeric(p['relit']/f'camera-{camera}-relighting.npz')
    np.testing.assert_array_equal(z['pixel_indices'],view['pixel_indices'])
    return dict(pixels=z['pixel_indices'],components=z['oracle_true_components_coarse_fine'][:,:,None],
                visibility=z['oracle_visibility'],grids=z['oracle_grids'])


def reference_view(root, view, camera):
    v = numeric(root/f'camera-{camera}.npz')
    m.require(set(v)=={'pixels','components','visibility','grids'}, 'Invalid assembled reference inventory')
    ids = view['pixel_indices']
    np.testing.assert_array_equal(v['pixels'],ids)
    m.require(v['components'].shape==(2,len(ids),1,3,3)
              and v['components'].dtype==np.float64 and (v['components']>=0).all()
              and np.array_equal(v['components'][:,:,:,0]+v['components'][:,:,:,1],v['components'][:,:,:,2]),
              'Assembled reference roles or radiometry changed')
    m.require(all(x['passed'] for x in convergence(v,('true',))['true'].values()),
              'Target reference does not pass numerical convergence')
    return v


def verified_phase(f,args,phase,root):
    r = m.read(root/'receipt.json')
    m.require(r['status']=='complete' and r['cleanup_verified'] and r['phase']==phase
              and r['commit']==args.commit and r['freeze_sha256']==args.freeze_sha256
              and r['authorization_sha256']==args.authorization_sha256 and r['backend']==f['backend']
              and set(r['outputs'])=={p.name for p in root.glob('*.npz')},
              f'Missing/foreign Gate 15 {phase} completion receipt')
    for name,identity in r['outputs'].items():
        m.check(root/name,identity)
    return root


def make_integrator(roles):
    from experiments.donut_relighting_gate6_v1 import integrate
    cfg = SimpleNamespace(ROLES=roles,POINT_BATCH=m.relight.POINT_BATCH,
                          DIRECTION_CHUNK=m.relight.DIRECTION_CHUNK,LIGHT=m.LIGHTS['L1'])
    return FunctionType(integrate.__code__,dict(integrate.__globals__,g=cfg))


def execute(f,args,paths,output):
    validate_runtime((Path('/authorization.json'),*paths.values(),*(Path('/endpoints')/arm for arm in m.ARMS
                                                                if args.phase=='held')))
    p = paths
    m.verify_input_files(f,p)
    m.parent.admit(p)
    from benchmarks.generate_bell_e11 import run_with_cleanup
    from experiments.bell_quadrature_e11e import controls
    from infrastructure.stage_sources import activate, PINS
    from infrastructure.verified_ray_backend import load
    import torch

    stage = args.phase
    reference = stage=='references'
    resources = f['resources']
    time_limit = resources['reference_inner_seconds' if reference else 'held_inner_seconds']
    output_limit = resources['reference_output_bytes' if reference else 'held_output_bytes']
    limits = dict(f['reference_work' if reference else 'held_work'])
    if reference:
        limits.update(sensitivity_BRDF=f['sensitivity']['BRDF_point_directions'],
                      sensitivity_light_weighted=f['sensitivity']['light_weighted_directions'],
                      sensitivity_environment=f['sensitivity']['environment_point_directions'])
    counters = dict.fromkeys(limits,0)
    output.mkdir()
    start = time.monotonic()
    artifacts = {}
    saved_bytes = 0
    r = dict(protocol=m.PROTOCOL,phase=stage,commit=args.commit,freeze_sha256=args.freeze_sha256,
             authorization_sha256=args.authorization_sha256,status='incomplete',counters=counters,
             cameras={},outputs=artifacts,cleanup_verified=False)

    def charge(key,count):
        m.require(time.monotonic()-start<time_limit and counters[key]+count<=limits[key],
                  f'Gate 15 resource/work limit: {key}')
        counters[key] += count

    def record(name,values):
        nonlocal saved_bytes
        path = output/name
        save(path,values)
        artifacts[name] = m.item(path)
        saved_bytes += artifacts[name]['bytes']
        m.require(saved_bytes < output_limit,'Gate 15 capture cap reached')

    def integrate_charge(counter,count):
        if counter=='independent_shadow_directions':
            charge('shadow_directions',count)
            charge('environment_point_directions',count)
        else:
            m.require(counter=='independent_BRDF_point_directions','Unexpected reference work')
            charge('BRDF_point_directions',count)

    try:
        m.require(torch.__version__=='1.8.1+cu111' and torch.version.cuda=='11.1'
                  and not torch._C._GLIBCXX_USE_CXX11_ABI and torch.cuda.device_count()==1
                  and 'A100' in torch.cuda.get_device_name(0), 'Frozen native runtime differs')
        torch.set_num_threads(resources['cpu_threads'])
        torch.cuda.set_per_process_memory_fraction(resources['cuda_allocator_fraction'])
        backend = load('predicate_fp64',f['image'])
        m.require(backend==f['backend'],'Corrected visibility backend differs')
        r.update(backend=backend,quadrature_controls=controls(),device=torch.cuda.get_device_name(0))
        activate('material',PINS['material'])
        from raytracing import RayTracer
        mesh = m.parent.g.mesh_arrays(p['oracle']/'geometry/mesh.ply')
        bounds = np.stack([mesh[0].min(0),mesh[0].max(0)]).astype(float)
        roles = ('true',) if reference else m.ARMS
        integrate = make_integrator(roles)
        cameras = m.parent.panel() if reference else m.HELD
        maximum = m.REFINE_REFERENCE if reference else m.REFINE_HELD

        def work():
            tracer = RayTracer(mesh[0].astype(np.float32),mesh[1].astype(np.int32))
            refined_total, points = 0,0
            for camera in cameras:
                view,_ = m.parent.view(camera,'oracle',p,bounds)
                expected = next(x['common'] for x in f['support']['cameras'] if x['camera']==camera)
                m.require(len(view['pixel_indices'])==expected,'Frozen common camera inventory differs')
                print(f'Gate 15 {stage} camera {camera}',flush=True)
                if reference and camera in m.HELD:
                    state = archived_held(p,view,camera)
                    gates = convergence(state,roles)
                    m.require(all(x['passed'] for x in gates['true'].values()),'Archived held targets changed')
                    r['cameras'][str(camera)] = dict(provenance='Gate 14 true Oracle',convergence=gates,refined_pixels=[])
                else:
                    if reference:
                        materials = dict(true={k:view[k] for k in ('axis','widths_major_minor','color','metallic')})
                    else:
                        from experiments.prepare_bell_gate13_relighting import endpoint_material
                        materials = {}
                        for arm in roles:
                            root = Path('/endpoints')/arm
                            receipt = m.read(root/'recovery.json')
                            m.require(receipt['commit']==args.commit and receipt['freeze_sha256']==args.freeze_sha256
                                      and receipt['authorization_sha256']==args.authorization_sha256
                                      and receipt['arm']==arm and receipt['optimizer_returns']==10000
                                      and receipt['status']=='complete' and receipt['cleanup_verified'],
                                      'Exact owned endpoint receipt required')
                            name = f'step-10000/camera-{camera}/materials.npz'
                            m.check(root/name,receipt['outputs'][name])
                            materials[arm],_ = endpoint_material(root/name,view)

                    def fetch(ids,grid,kind):
                        with torch.no_grad():
                            z = integrate(view,materials,ids['rows'],grid,tracer,torch,integrate_charge)
                        z['components'] = np.moveaxis(z['components'],0,1)
                        validate_capture(z,ids['pixels'],grid,len(roles))
                        record(f'{camera}-{kind}-{grid}.npz',z)
                        return z

                    state,refined,gates = paired(view['pixel_indices'],fetch,roles,refined_total,maximum)
                    refined_total += len(refined)
                    points += expected
                    r['cameras'][str(camera)] = dict(provenance='new independent Kurt midpoint',
                                                    convergence=gates,refined_pixels=refined)
                record(f'camera-{camera}.npz',state)
            r['refined_total'] = refined_total
            count = f['reference_observations_to_generate'] if reference else sum(
                x['common'] for x in f['support']['cameras'] if x['camera'] in m.HELD)
            m.require(points==count and all(counters[k]==v for k,v in
                      m.angular_work(points,refined_total,len(roles)).items()),'Incomplete exact integration work')
            if reference:
                from infrastructure.bell_illumination_sensitivity_gate15 import execute as sensitivity
                with torch.no_grad():
                    r['sensitivity'] = sensitivity(f,p,torch,charge,record)
                m.require(all(counters[k]==v for k,v in limits.items() if k.startswith('sensitivity_')),
                          'Incomplete cached sensitivity work')

        run_with_cleanup(work,torch)
        r['cleanup_verified'] = True
        r['status'] = 'complete'
    except BaseException as exc:
        r.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        r.update(elapsed_seconds=time.monotonic()-start,host_peak_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                 cuda_peak_bytes=torch.cuda.max_memory_allocated())
        m.write(output/'receipt.json',r)
        m.require(saved_bytes+(output/'receipt.json').stat().st_size<output_limit,'Final capture cap reached')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('preflight','references','held'))
    for flag in ('commit','freeze-sha256','authorization-sha256'):
        cli.add_argument('--'+flag,required=True)
    cli.add_argument('--authorization',type=Path,default=Path('/authorization.json'))
    a = cli.parse_args()
    preflight = a.phase=='preflight'
    f = m.freeze(a.freeze_sha256,verify_archives=preflight)
    m.require(len(a.commit)==40 and m.read(a.authorization)==m.authorization(f,a.commit,a.freeze_sha256)
              and m.digest(a.authorization)==a.authorization_sha256,'Exact separate Gate 15 approval required')
    p = m.paths(f,native=not preflight)
    if preflight:
        out = Path(f['host_output'])
        m.require(not out.exists() and out.parent.is_dir(),'Fresh output required')
        m.parent.admit(p)
        print(out,f['image'],sep='\n')
        for key,path in p.items():
            print(str(path)+'\t/inputs/'+key)
    else:
        execute(f,a,p,Path('/outputs')/a.phase)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,interrupted)
    main()
