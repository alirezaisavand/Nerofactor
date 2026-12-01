"""Independent held-view integration on the immutable Gate 15 oracle support."""
from pathlib import Path
from types import FunctionType, SimpleNamespace
import resource
import time

import numpy as np

from benchmarks import bell_tensor_gate16 as m
from benchmarks.donut_recovery_v1 import numeric
from experiments import bell_illumination_reference_gate15 as reference
from experiments.donut_reconstructed_geometry_v1 import save
from experiments.prepare_bell_gate13_relighting import endpoint_material


def validate_capture(z,pixels,grid,count):
    m.require(z['components'].shape==(len(pixels),count,3,3),'Gate 16 role/pixel axes differ')
    # The accepted Gate 14 validator handles two roles. Verify all pairs for
    # the six-role third light with the same component and grid definitions.
    m.require(count in (2,6),'Unexpected Gate 16 held role count')
    for i in range(0,count,2):
        reference.validate_capture(dict(z,components=z['components'][:,i:i+2]),pixels,grid,2)


def solve(pixels,fetch,roles,total):
    replay=FunctionType(reference.paired.__code__,dict(reference.paired.__globals__,validate_capture=validate_capture))
    return replay(pixels,fetch,roles,total,m.g15.REFINE_HELD)


def make_integrator(roles,light):
    from experiments.donut_relighting_gate6_v1 import integrate
    cfg=SimpleNamespace(ROLES=roles,POINT_BATCH=m.g15.relight.POINT_BATCH,
                        DIRECTION_CHUNK=m.g15.relight.DIRECTION_CHUNK,LIGHT=light)
    return FunctionType(integrate.__code__,dict(integrate.__globals__,g=cfg))


def material(root,inventory,camera,view,tensor):
    from benchmarks.donut_relighting_gate6_v1 import physical_axes
    name=f'step-10000/camera-{camera}/materials.npz'
    path=m.check(root/name,inventory[name])
    result,_=endpoint_material(path,view)
    if tensor:
        z=numeric(path)
        q=z['Q_tensor_direct'][z['hit_mask']]
        m.require(np.max(abs(q-z['Q_world'][z['hit_mask']]))<=m.pair.d9.REPRESENTATION['export_world_Q_atol'],
                  'Direct tensor and exported axes differ')
        result['widths_major_minor'],result['axis'],_=physical_axes(q,view['normals'])
    return result


def execute(f,args,p):
    from benchmarks.generate_bell_e11 import run_with_cleanup
    from experiments.bell_quadrature_e11e import controls
    from infrastructure.stage_sources import activate,PINS
    from infrastructure.verified_ray_backend import load
    import torch

    roots={arm:Path('/endpoints')/arm for arm in m.ARMS}
    reference.validate_runtime((args.authorization,*p.values(),*roots.values()))
    refs,archived,old_held=m.archives(f,p)
    m.g15.parent.admit(p)
    all_fields=dict(archived)
    for arm,root in roots.items():
        r=m.read(root/'recovery.json')
        m.require(r['commit']==args.commit and r['freeze_sha256']==args.freeze_sha256
                  and r['authorization_sha256']==args.authorization_sha256 and r['protocol']==m.PROTOCOL
                  and r['arm']==arm and r['optimizer_returns']==10000 and r['status']=='complete'
                  and r['scientific_work_complete'] and r['cleanup_verified'],'Foreign held tensor endpoint')
        all_fields[arm]=(root,r['outputs'])
    out=Path('/outputs/held')
    out.mkdir()
    resources=f['resources']
    start=time.monotonic()
    counters={light:dict.fromkeys(f['held_work'][light],0) for light in m.ROLES}
    records={}
    r=dict(protocol=m.PROTOCOL,phase='held',commit=args.commit,freeze_sha256=args.freeze_sha256,
           authorization_sha256=args.authorization_sha256,status='incomplete',cleanup_verified=False,
           counters=counters,outputs=records,lights=f['lights'],views={})
    written=0

    def record(name,arrays):
        nonlocal written
        path=out/name
        save(path,arrays)
        records[name]=m.item(path)
        written+=records[name]['bytes']
        m.require(written<resources['held_output_bytes'],'Held capture output limit')

    def charge(key,count):
        ledger=counters[light]
        m.require(time.monotonic()-start<resources['held_inner_seconds']
                  and ledger[key]+count<=f['held_work'][light][key],'Held angular work or time limit')
        ledger[key]+=count

    def integration_charge(key,count):
        if key=='independent_shadow_directions':
            charge('shadow_directions',count)
            charge('environment_point_directions',count)
        else:
            m.require(key=='independent_BRDF_point_directions','Unexpected integrator work')
            charge('BRDF_point_directions',count)

    def work():
        tracer=RayTracer(v.astype(np.float32),triangles.astype(np.int32))
        nonlocal light
        for light,roles in m.ROLES.items():
            total,points=0,0
            rows={}
            r['views'][light]=rows
            integrate=make_integrator(roles,f['lights'][light])
            for c in m.HELD:
                print(f'Gate 16 held {light} camera {c}',flush=True)
                view,_=m.g15.parent.view(c,'oracle',p,bounds)
                pix=view['pixel_indices']
                base_ref=reference.reference_view(refs,view,c)
                fields={arm:material(*all_fields[arm],c,view,arm in m.ARMS) for arm in roles if arm!='truth'}
                if 'truth' in roles:
                    fields['truth']={k:view[k] for k in ('axis','widths_major_minor','color','metallic')}

                def fetch(ids,grid,kind):
                    with torch.no_grad():
                        z=integrate(view,fields,ids['rows'],grid,tracer,torch,integration_charge)
                    z['components']=np.moveaxis(z['components'],0,1)
                    validate_capture(z,ids['pixels'],grid,len(roles))
                    if kind=='base':
                        j=list(m.g15.BASE).index(grid)
                        np.testing.assert_array_equal(z['visibility'],base_ref['visibility'][j])
                    record(f'{light}-{c}-{kind}-{grid}.npz',z)
                    return z

                state,refined,gates=solve(pix,fetch,roles,total)
                pts,archive=m.archived_l1_held(p,old_held,c)
                np.testing.assert_array_equal(pts,pix)
                if light=='L1':
                    for a,values in archive.items():
                        m.require(values.shape==(2,len(pix),3,3),'Archived L1 held axes differ')
                total+=len(refined)
                points+=len(pix)
                rows[str(c)]=dict(refined_pixels=refined,convergence=gates)
                record(f'{light}-camera-{c}.npz',state)
            m.require(points==19516 and counters[light]==m.g15.angular_work(points,total,len(roles)),
                      'Incorrect held support or execution ledger')

    light=None
    try:
        m.require(torch.__version__=='1.8.1+cu111' and torch.version.cuda=='11.1'
                  and not torch._C._GLIBCXX_USE_CXX11_ABI and torch.cuda.device_count()==1
                  and 'A100' in torch.cuda.get_device_name(0),'Frozen held runtime differs')
        torch.set_num_threads(resources['cpu_threads'])
        torch.cuda.set_per_process_memory_fraction(resources['cuda_allocator_fraction'])
        backend=load('predicate_fp64',f['image'])
        m.require(backend==f['backend'],'Frozen held visibility backend differs')
        r.update(backend=backend,quadrature_controls=controls())
        activate('material',PINS['material'])
        from raytracing import RayTracer
        v,triangles=m.g15.parent.g.mesh_arrays(p['oracle']/'geometry/mesh.ply')
        bounds=np.stack([v.min(0),v.max(0)]).astype(float)
        run_with_cleanup(work,torch)
        r.update(status='complete',cleanup_verified=True)
    except BaseException as exc:
        r.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        r.update(elapsed_seconds=time.monotonic()-start,host_peak_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                 cuda_peak_bytes=torch.cuda.max_memory_allocated())
        m.write(out/'receipt.json',r)
        m.require(written+(out/'receipt.json').stat().st_size<resources['held_output_bytes'],'Final held output limit')


def verify(f,args,p,batch):
    refs,_,_=m.archives(f,p)
    root=batch/'held'
    r=reference.verified_phase(f,args,'held',root)
    saved=m.read(r/'receipt.json')
    m.require(saved['protocol']==m.PROTOCOL and saved['lights']==f['lights']
              and saved['elapsed_seconds']<f['resources']['held_inner_seconds']
              and saved['host_peak_RSS']<64*1024**3 and saved['quadrature_controls']['status']=='pass',
              'Incomplete held phase resources or identity')
    v,_=m.g15.parent.g.mesh_arrays(p['oracle']/'geometry/mesh.ply')
    bounds=np.stack([v.min(0),v.max(0)]).astype(float)
    consumed=set()
    for light,roles in m.ROLES.items():
        total=0
        for c in m.HELD:
            view,_=m.g15.parent.view(c,'oracle',p,bounds)
            base=reference.reference_view(refs,view,c)
            def fetch(ids,grid,kind):
                name=f'{light}-{c}-{kind}-{grid}.npz'
                consumed.add(name)
                z=numeric(root/name)
                if kind=='base':
                    np.testing.assert_array_equal(z['visibility'],base['visibility'][list(m.g15.BASE).index(grid)])
                return z
            state,selected,gates=solve(view['pixel_indices'],fetch,roles,total)
            expected=saved['views'][light][str(c)]
            m.require(selected==expected['refined_pixels'],'Held refinement decisions differ')
            for role,components in gates.items():
                for name,gate in components.items():
                    other=expected['convergence'][role][name]
                    m.require(gate['passed'] and other['passed'],'Held quadrature gate failed')
                    for key in ('maximum_rgb_difference','relative_l2'):
                        np.testing.assert_allclose(gate[key],other[key],atol=2e-12,rtol=0)
            name=f'{light}-camera-{c}.npz'
            consumed.add(name)
            arrays=numeric(root/name)
            for key,z in state.items():
                np.testing.assert_array_equal(z,arrays[key])
            total+=len(selected)
        m.require(saved['counters'][light]==m.g15.angular_work(19516,total,len(roles)),'Held work replay differs')
    m.require(consumed==set(saved['outputs']),'Unconsumed held captures')
    return saved
