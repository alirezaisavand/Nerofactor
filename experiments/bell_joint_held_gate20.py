"""Independent common-grid evaluation of learned material under three lights."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import inspect
import resource
import time

import numpy as np

from benchmarks import bell_joint_gate20 as m
from experiments import bell_illumination_reference_gate15 as reference
from experiments.bell_tensor_gate16_v2 import replace
from experiments.bell_tensor_held_gate16 import material
from experiments.cat_confirmation_render_gate18 import solve as refine, validate_capture
from experiments.donut_reconstructed_geometry_v1 import save


def numeric_state_hash(arrays):
    """Same ordered byte digest as the original native state witness."""
    h=sha256()
    for name,a in sorted(arrays.items()):
        h.update(name.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def endpoint_light(root,receipt):
    path='step-10000/outer-light-state.npz'
    arrays=m.numeric(m.check(root/path,receipt['outputs'][path]))
    shapes = {}
    for layer,(width_in,width_out) in enumerate(((72,256),(256,256),(256,256),(256,3))):
        for key,shape in (('bias',(width_out,)),('weight_g',(width_out,1)),('weight_v',(width_out,width_in))):
            shapes[f'{2*layer}.{key}']=shape
    m.require(set(arrays)==set(shapes) and all(a.shape==shapes[k] and a.dtype==np.float32
              and np.isfinite(a).all() for k,a in arrays.items()),'Invalid numeric directional MLP state')
    m.require(numeric_state_hash(arrays)==receipt['learned_light_witnesses'][-1]['outer_sha256'],
              'Directional MLP state is foreign to the fresh 10k endpoint')
    return arrays


def directional_model(state,field,torch,device):
    """Construct only the original direct-light MLP from numeric weights."""
    model=field.make_predictor(72,3,activation='exp',exp_max=m.LEARNED['exp_logit_cap']).to(device).eval()
    model.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()},strict=True)
    # Inference caches exactly the same effective weight that the native
    # weight-normalization pre-hook recomputes on each call.
    for layer in (0,2,4,6):
        torch.nn.utils.remove_weight_norm(model[layer])
    material=SimpleNamespace(cfg={'outer_light_version':'direction'},sph_enc=field.generate_ide_fn(5),outer_light=model)

    def light(directions):
        return field.MCShadingNetwork.predict_outer_lights(material,None,directions.to(torch.float32))
    return light


def validate_reloaded_map(root,receipt,model,torch):
    name='step-10000/illumination.npz'
    saved=m.numeric(m.check(root/name,receipt['outputs'][name]))
    directions=saved['directions']
    m.require(directions.shape==(128,256,3) and directions.dtype==np.float64,'Unexpected native light map grid')
    values=model(torch.from_numpy(directions.reshape(-1,3)).cuda()).cpu().numpy().reshape(directions.shape)
    from benchmarks.bell_known_l2_v1 import validate_map
    return dict(validate_map(values,saved['linear_RGB']),passed=True,input_directions=int(values.size//3))


def integrator(lights,learned):
    """Share the original BVH visibility, quadrature and BRDF across six outputs."""
    from experiments.donut_relighting_gate6_v1 import integrate
    from benchmarks.bell_reference_e11 import environment

    def get_lights(wi,visible,charge,torch):
        cost=wi.shape[0]*wi.shape[1]
        charge('environment_point_directions',2*cost)
        values={name:environment(wi,lights[name]) for name in ('L1','third')}
        # The original directional MLP only matters for unoccluded rays.
        # Keep FP32 rounding identical to its native input convention.
        sampled=wi[visible]
        for arm,fn in learned.items():
            charge('learned_environment_point_directions',len(sampled))
            output=torch.zeros_like(wi)
            if len(sampled):
                output[visible]=fn(sampled).to(wi.dtype)
            values[arm]=output
        return values

    code=replace(inspect.getsource(integrate),(
        ('from benchmarks.bell_reference_e11 import basis, environment','from benchmarks.bell_reference_e11 import basis'),
        ('for arm in g.ROLES]', 'for arm in g.ARMS]'),
        ("            light = environment(wi,g.LIGHT)",'            lights = g.get_lights(wi,visible,charge,torch)'),
        ("                rgb[i] += weighted_components(torch,fd,fs,light,cosine,visible,weight)",
         "                for j,key in g.ROUTES[i]:\n"
         "                    charge('component_point_directions',cost)\n"
         "                    rgb[j] += weighted_components(torch,fd,fs,lights[key],cosine,visible,weight)"),
        ("'independent_shadow_directions'","'shadow_directions'"),
        ("'independent_BRDF_point_directions'","'BRDF_point_directions'"),
    ))
    routes=[[(m.ROLES.index(f'{arm}/{light}'),arm if light=='estimated' else light) for light in m.LIGHTS]
            for arm in m.ARMS]
    g=SimpleNamespace(ROLES=m.ROLES,ARMS=m.ARMS,ROUTES=routes,get_lights=get_lights,
                      POINT_BATCH=m.g15.relight.POINT_BATCH,DIRECTION_CHUNK=m.g15.relight.DIRECTION_CHUNK)
    namespace=dict(g=g,np=np)
    exec(compile(code,'gate20-held-integrator','exec'),namespace)
    return namespace['integrate']


def solve(f,p,refs,fetch):
    total=points=visible=0
    results={}
    for c in m.HELD:
        view,_=m.gate19.view(p,c,'oracle')
        base=reference.reference_view(refs,view,c)
        def grid(ids,n,kind):
            nonlocal visible
            z=fetch(c,view,ids,n,kind)
            validate_capture(z,ids['pixels'],n,len(m.ROLES))
            if kind=='base':
                np.testing.assert_array_equal(z['visibility'],base['visibility'][list(m.g15.BASE).index(n)])
            visible+=int(z['visibility'].sum())
            return z
        state,refined,gates=refine(view['pixel_indices'],grid,m.ROLES,total,m.g15.REFINE_HELD)
        results[str(c)]=(state,dict(points=len(view['pixel_indices']),refined_pixels=refined,convergence=gates))
        total+=len(refined)
        points+=len(view['pixel_indices'])
    actual=dict(m.work(points,total),learned_environment_point_directions=2*visible)
    m.require(points==19516 and all(v<=f['held_work'][k] for k,v in actual.items()),
              'Gate 20 held support or work ceiling differs')
    return results,actual


def execute(f,args,p):
    import torch
    from benchmarks.generate_bell_e11 import run_with_cleanup
    from experiments.bell_quadrature_e11e import controls
    from infrastructure.stage_sources import PINS, activate
    from infrastructure.verified_ray_backend import load

    roots={a:Path('/endpoints')/a for a in m.ARMS}
    reference.validate_runtime((args.authorization,*p.values(),*roots.values()))
    m.g13.admit(p)
    refs,_,_=m.archives(f,p)
    out=Path('/outputs/held')
    out.mkdir()
    resources=f['resources']
    start=time.monotonic()
    counters=dict.fromkeys(f['held_work'],0)
    r=dict(protocol=m.PROTOCOL,phase='held',commit=args.commit,freeze_sha256=args.freeze_sha256,
           authorization_sha256=args.authorization_sha256,status='incomplete',cleanup_verified=False,
           counters=counters,outputs={},views={},roles=list(m.ROLES),light_reloads={},endpoint_receipts={},
           optimizer_returns=0,primary_rays=0,checkpoint_loads=0)
    written=0

    def record(name,arrays):
        nonlocal written
        path=out/name
        save(path,arrays)
        r['outputs'][name]=m.item(path)
        written+=r['outputs'][name]['bytes']
        m.require(written<resources['held_output_bytes'],'Gate 20 numeric output limit')

    def charge(key,count):
        counters[key]+=count
        m.require(time.monotonic()-start<resources['held_inner_seconds'] and counters[key]<=f['held_work'][key],
                  'Gate 20 held direction or time limit')

    def work():
        m.require(torch.__version__=='1.8.1+cu111' and torch.version.cuda=='11.1' and torch.cuda.device_count()==1
                  and not torch._C._GLIBCXX_USE_CXX11_ABI and 'A100' in torch.cuda.get_device_name(0),
                  'Frozen Gate 20 A100 runtime differs')
        torch.set_num_threads(resources['cpu_threads'])
        torch.cuda.set_per_process_memory_fraction(resources['cuda_allocator_fraction'])
        r.update(backend=load('predicate_fp64',f['image']),quadrature_controls=controls())
        m.require(r['backend']==f['backend'],'Frozen Gate 20 BVH differs')
        activate('material',PINS['material'])
        from raytracing import RayTracer
        from network import field
        v,faces=m.g13.g.mesh_arrays(p['oracle']/'geometry/mesh.ply')
        tracer=RayTracer(v.astype(np.float32),faces.astype(np.int32))
        models,receipts={},{}
        with torch.no_grad():
            for arm,root in roots.items():
                witness=training_receipt(f,args,root,arm)
                receipts[arm]=witness
                r['endpoint_receipts'][arm]=m.item(root/'recovery.json')
                models[arm]=directional_model(endpoint_light(root,witness),field,torch,'cuda')
                r['light_reloads'][arm]=validate_reloaded_map(root,witness,models[arm],torch)
            m.require(sum(row['input_directions'] for row in r['light_reloads'].values())==f['light_reload_map_directions'],
                      'Gate 20 restored illumination witness work differs')
            integrate=integrator(f['lights'],models)
            fields={}

            def fetch(c,view,ids,n,kind):
                if c not in fields:
                    fields[c]={a:material(root,receipts[a]['outputs'],c,view,a==m.AMBIENT) for a,root in roots.items()}
                    print(f'Gate 20 held camera {c}',flush=True)
                z=integrate(view,fields[c],ids['rows'],n,tracer,torch,charge)
                z['components']=np.moveaxis(z['components'],0,1)
                record(f'{c}-{kind}-{n}.npz',z)
                return z

            views,actual=solve(f,p,refs,fetch)
            m.require(actual==counters,'Gate 20 exact independent work differs')
            for c,(state,row) in views.items():
                record(f'camera-{c}.npz',state)
                r['views'][c]=row

    try:
        run_with_cleanup(work,torch)
        r.update(status='complete',cleanup_verified=True)
    except BaseException as exc:
        r.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        m.write(out/'receipt.json',dict(r,elapsed_seconds=time.monotonic()-start,
                host_peak_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                cuda_peak_bytes=torch.cuda.max_memory_allocated()))
        m.require(written+(out/'receipt.json').stat().st_size<resources['held_output_bytes'],'Final held output limit')


def training_receipt(f,args,root,arm):
    r=m.read(root/'recovery.json')
    m.require(r['protocol']==m.PROTOCOL and r['arm']==arm and r['commit']==args.commit
              and r['freeze_sha256']==args.freeze_sha256 and r['authorization_sha256']==args.authorization_sha256
              and r['status']=='complete' and r['scientific_work_complete'] and r['cleanup_verified']
              and r['optimizer_returns']==10000 and r['counters']==f['arms'][arm]['work']
              and r['geometry']=='oracle' and r['backend']==f['backend'] and r['matched_support']==f['support'],
              'Foreign or incomplete Gate 20 training receipt')
    return r


def verify(f,args,p,batch):
    refs,_,_=m.archives(f,p)
    root=reference.verified_phase(f,args,'held',batch/'held')
    r=m.read(root/'receipt.json')
    m.require(r['protocol']==m.PROTOCOL and r['roles']==list(m.ROLES)
              and r['quadrature_controls']['status']=='pass' and r['host_peak_RSS']<64*1024**3
              and r['elapsed_seconds']<f['resources']['held_inner_seconds']
              and sum(a['bytes'] for a in r['outputs'].values())+(root/'receipt.json').stat().st_size
                  < f['resources']['held_output_bytes']
              and r['optimizer_returns']==r['primary_rays']==r['checkpoint_loads']==0,'Foreign Gate 20 held receipt')
    for arm in m.ARMS:
        witness=r['light_reloads'][arm]
        m.check(batch/arm/'recovery.json',r['endpoint_receipts'][arm])
        m.require(witness['passed'] and witness['input_directions']==32768
                  and witness['maximum_absolute']<=m.LEARNED['light_map_max_abs']
                  and witness['relative_L2']<=m.LEARNED['light_map_relative_L2'],'Failed restored learned-light witness')

    used=set()
    def capture(name):
        used.add(name)
        return m.numeric(root/name)

    views,work=solve(f,p,refs,lambda c,view,ids,n,kind:capture(f'{c}-{kind}-{n}.npz'))
    m.require(r['counters']==work and set(views)==set(r['views']),'Replayed independent work or support differs')
    for c,(state,row) in views.items():
        saved=capture(f'camera-{c}.npz')
        for key,z in state.items():
            np.testing.assert_array_equal(z,saved[key])
        old=r['views'][c]
        m.require(old['refined_pixels']==row['refined_pixels'] and old['points']==row['points'],
                  'Gate 20 paired refinement differs')
        for role,components in row['convergence'].items():
            for k,v in components.items():
                prior=old['convergence'][role][k]
                m.require(v['passed'] and prior['passed'],'Mandatory component convergence differs')
                for key in ('maximum_rgb_difference','relative_l2'):
                    np.testing.assert_allclose(v[key],prior[key],atol=2e-12,rtol=0)
    m.require(used==set(r['outputs']),'Unverified Gate 20 captures')
    return r
