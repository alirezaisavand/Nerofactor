"""Gate 19 adapter for O1 training, bounded reference probes and held rendering."""
import argparse
import resource
from pathlib import Path
import signal
import sys
import time
from textwrap import indent

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_geometry_tensor_gate19 as m
from experiments import bell_tensor_gate16_v2 as parent
from experiments import cat_confirmation_gate18_v5 as cat
from experiments import cat_confirmation_render_gate18 as capture
from experiments.bell_illumination_reference_gate15 import validate_runtime, verified_phase
from experiments.bell_tensor_held_gate16 import make_integrator, material
from experiments.cat_confirmation_gate18 import completed_phase
from experiments.donut_reconstructed_geometry_v1 import interrupted, save


def trainer_source():
    forward = """                if tensor_plan:
                    u=tensor_math.frame(n)
                    q=tensor_math.chart_q(mx,my,axis,u)
                    o=shader.shade_tensor(p,n,wo,q,u,kd,metallic,900000+draw,False)
                else:
                    _,o=shader.shade_anisotropic_mixed(p,n,wo,mx,my,metallic,kd,rotation,(rotation+1)/2,None,False)
"""
    return parent.replace(parent.trainer_source(), (
        ("with evaluation_scope(shader,torch,np),torch.no_grad(),native_tensor_default(torch),light_path('compatibility',32):",
         "with evaluation_scope(shader,torch,np) as scope,torch.no_grad(),native_tensor_default(torch),light_path('compatibility',32):"),
        (forward, '                with acquisition.compatibility_diffuse(shader,draw,torch):\n' + indent(forward, '    ')),
        ('        coarse,reference=acquisition.compatibility_rgb(58,ix)',
         "        report['compatibility_diffuse']=acquisition.compatibility_witness(scope,first['pixel_indices'][ix])\n"
         '        coarse,reference=acquisition.compatibility_rgb(58,ix)'),
        ("'rotated L2, archived Gate 15 FP64 reference'", "'rotated L2, Gate 19 O1-only FP64 validation probe'"),
    ))


class Acquisition(parent.Acquisition):
    freeze = staticmethod(m.freeze)
    runtime = cat.archived.bind(parent.Acquisition.runtime, m=m)
    compatibility_diffuse = cat.Acquisition.compatibility_diffuse
    compatibility_witness = cat.Acquisition.compatibility_witness

    def __init__(self, f, p, args):
        super().__init__(f, p, args)
        self.diffuse_hashes = []

    def dataset(self, f, root, admission, verification):
        m.require((root,admission,verification)==(self.p['oracle'],self.p['admission'],self.p['verification']),
                  'Gate 19 acquisition paths differ')
        if self.record is not None:
            self.record.verify(f['support']['photometric_index_sha256'])
        return m.dataset(f,self.p,'O1',self.reference)

    def compatibility_rgb(self, camera, indices):
        m.require(camera == m.CAMERA and self.kind == 'O1', 'Gate 19 compatibility camera or geometry differs')
        validate_runtime((Path('/outputs/reference'),))
        root = verified_phase(self.f,self.args,'reference',Path('/outputs/reference'))
        m.require(m.read(root/'receipt.json')['protocol']==m.PROTOCOL,'Foreign O1 compatibility reference')
        z = m.numeric(root/f'L1-camera-{camera}.npz')
        np.testing.assert_array_equal(z['pixels'],self.f['compatibility_diffuse']['pixels'])
        np.testing.assert_array_equal(self.data_pixels(camera)[indices],z['pixels'])
        return z['components'][:,:,0,2]

    def data_pixels(self, camera):
        return m.view(self.p,camera,'O1')[0]['pixel_indices']


train = cat.archived.bind(parent.native.train, m=m, trainer_source=trainer_source, Acquisition=Acquisition)


def cases(f, p, phase):
    if phase == 'reference':
        d,_ = m.view(p,m.CAMERA,'O1')
        rows = np.linspace(0,len(d['pixel_indices'])-1,24).astype(int)
        d = {key:value[rows] for key,value in d.items() if len(value)==len(d['pixel_indices'])}
        np.testing.assert_array_equal(d['pixel_indices'],f['compatibility_diffuse']['pixels'])
        return {'L1': ('true-O1',)}, {m.CAMERA:d}, {'L1':f['reference_work']}, 24
    return m.ROLES, {c:m.view(p,c,'O1')[0] for c in m.HELD}, f['held_work'], m.g15.REFINE_HELD


def solve(f, p, phase, fetch):
    roles, views, limits, cap = cases(f,p,phase)
    inventory = m.read(m.ROOT/m.g13.INVENTORY)
    receipts = {}
    for light, fields in roles.items():
        total = 0
        for c, view in views.items():
            def grid(ids, n, suffix):
                z = fetch(light,c,view,fields,ids,n,suffix)
                if phase == 'held' and suffix == 'base':
                    archive = p['gate12']/f'{c}-O1-base-{n}.npz'
                    a = m.numeric(m.check(archive,inventory['files']['gate12'][archive.name]))
                    rows = np.searchsorted(a['pixels'],z['pixels'])
                    np.testing.assert_array_equal(a['pixels'][rows],z['pixels'])
                    np.testing.assert_array_equal(a['visibility'][rows,0],z['visibility'])
                return z
            state, refined, gates = capture.solve(view['pixel_indices'],grid,fields,total,cap)
            total += len(refined)
            receipts.setdefault(light,{})[str(c)] = (state,dict(refined_pixels=refined,convergence=gates,
                                                               points=len(view['pixel_indices'])))
        actual = m.g15.angular_work(sum(len(v['pixel_indices']) for v in views.values()),total,len(fields))
        m.require(all(v<=limits[light][key] for key,v in actual.items()),'Gate 19 reference or held limit differs')
        yield light, receipts[light], actual


def rendering(f,args,p,phase):
    import torch
    from benchmarks.generate_bell_e11 import run_with_cleanup
    from experiments.bell_quadrature_e11e import controls
    from infrastructure.stage_sources import PINS, activate
    from infrastructure.verified_ray_backend import load

    role_map, _, limits, _ = cases(f,p,phase)
    resources = f['resources']; start = time.monotonic()
    inner, output = (resources[f'{phase}_{key}'] for key in ('inner_seconds','output_bytes'))
    root = Path('/outputs')/phase; root.mkdir()
    counters = {light:dict.fromkeys(limits[light],0) for light in role_map}
    receipt = dict(protocol=m.PROTOCOL,phase=phase,commit=args.commit,freeze_sha256=args.freeze_sha256,
                   authorization_sha256=args.authorization_sha256, status='incomplete', cleanup_verified=False,
                   counters=counters, outputs={}, views={}, optimizer_returns=0, checkpoint_loads=0, primary_rays=0)
    written = 0

    def record(name, arrays):
        nonlocal written
        path = root/name
        save(path,arrays)
        receipt['outputs'][name]=m.item(path)
        written+=receipt['outputs'][name]['bytes']
        m.require(written<output,'Gate 19 numeric output cap')

    def work():
        m.require(torch.__version__=='1.8.1+cu111' and torch.version.cuda=='11.1' and torch.cuda.device_count()==1
                  and not torch._C._GLIBCXX_USE_CXX11_ABI and 'A100' in torch.cuda.get_device_name(0),
                  'Frozen A100 runtime differs')
        torch.set_num_threads(resources['cpu_threads'])
        torch.cuda.set_per_process_memory_fraction(resources['cuda_allocator_fraction'])
        m.g13.admit(p)
        receipt.update(backend=load('predicate_fp64',f['image']),quadrature_controls=controls())
        m.require(receipt['backend']==f['backend'],'Gate 19 corrected BVH differs')
        activate('material',PINS['material'])
        from raytracing import RayTracer
        vertices, faces = m.g13.g.mesh_arrays(p['O1']/'candidate.ply')
        tracer = RayTracer(vertices.astype(np.float32),faces.astype(np.int32))
        endpoints = {}
        if phase == 'held':
            for arm in m.ARMS:
                r=Path('/endpoints')/arm
                validate_runtime((r,))
                witness=m.read(r/'recovery.json')
                m.require(witness['protocol']==m.PROTOCOL and witness['commit']==args.commit
                          and witness['freeze_sha256']==args.freeze_sha256
                          and witness['authorization_sha256']==args.authorization_sha256
                          and witness['status']=='complete' and witness['cleanup_verified']
                          and witness['scientific_work_complete'] and witness['optimizer_returns']==10000,
                          'Gate 19 held endpoint is incomplete or foreign')
                endpoints[arm]=r,witness['outputs']
        integrators = {key:make_integrator(roles,f['lights'][key]) for key,roles in role_map.items()}
        inputs = {}

        def fetch(light,c,view,roles,ids,n,suffix):
            if (light,c) not in inputs:
                fields={arm:material(*endpoints[arm],c,view,True) for arm in roles if arm!='true-O1'}
                if 'true-O1' in roles:
                    fields['true-O1']={key:view[key] for key in ('widths_major_minor','axis','color','metallic')}
                inputs[light,c]=fields
            def charge(counter,count):
                keys = ('shadow_directions','environment_point_directions') if counter=='independent_shadow_directions' else ('BRDF_point_directions',)
                m.require(counter in ('independent_shadow_directions','independent_BRDF_point_directions')
                          and time.monotonic()-start<inner,'Gate 19 integration work or time cap')
                for key in keys:
                    counters[light][key]+=count
                    m.require(counters[light][key]<=limits[light][key],'Gate 19 direction budget exceeded')
            with torch.no_grad():
                z=integrators[light](view,inputs[light,c],ids['rows'],n,tracer,torch,charge)
            z['components']=np.moveaxis(z['components'],0,1)
            capture.validate_capture(z,ids['pixels'],n,len(roles))
            record(f'{light}-{c}-{suffix}-{n}.npz',z)
            return z

        for light,views,actual in solve(f,p,phase,fetch):
            m.require(actual==counters[light],'Gate 19 exact integration accounting differs')
            receipt['views'][light]={}
            for c,(state,row) in views.items():
                record(f'{light}-camera-{c}.npz',state)
                receipt['views'][light][c]=row

    try:
        run_with_cleanup(work,torch)
        receipt.update(status='complete',cleanup_verified=True)
    except BaseException as exc:
        receipt.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        m.write(root/'receipt.json',dict(receipt,elapsed_seconds=time.monotonic()-start,
                host_peak_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                cuda_peak_bytes=torch.cuda.max_memory_allocated()))


def verify_render(f,args,p,batch,phase):
    root=verified_phase(f,args,phase,batch/phase)
    r=m.read(root/'receipt.json')
    m.require(r['protocol']==m.PROTOCOL and r['quadrature_controls']['status']=='pass'
              and r['elapsed_seconds']<f['resources'][f'{phase}_inner_seconds']
              and sum(v['bytes'] for v in r['outputs'].values()) + (root/'receipt.json').stat().st_size
                    < f['resources'][f'{phase}_output_bytes']
              and r['host_peak_RSS']<64*1024**3 and r['optimizer_returns']==r['checkpoint_loads']==r['primary_rays']==0,
              'Gate 19 render receipt differs')
    used=set()

    def load(name):
        used.add(name)
        return m.numeric(root/name)

    def fetch(light,c,view,roles,ids,n,suffix):
        return load(f'{light}-{c}-{suffix}-{n}.npz')

    for light,views,actual in solve(f,p,phase,fetch):
        m.require(actual==r['counters'][light] and set(r['views'][light])==set(views),'Gate 19 render inventory differs')
        for c,(state,row) in views.items():
            saved=load(f'{light}-camera-{c}.npz')
            for key in state:
                np.testing.assert_array_equal(saved[key],state[key])
            prior=r['views'][light][c]
            m.require(row['refined_pixels']==prior['refined_pixels'] and row['points']==prior['points'],
                      'Gate 19 refinement replay differs')
            for role,components in row['convergence'].items():
                for k,v in components.items():
                    old=prior['convergence'][role][k]
                    m.require(v['passed'] and old['passed'],'Gate 19 mandatory component convergence differs')
                    for field in ('maximum_rgb_difference','relative_l2'):
                        np.testing.assert_allclose(v[field],old[field],atol=2e-12,rtol=0)
    m.require(used==set(r['outputs']),'Gate 19 unverified numeric output')
    return r


def verify_training(f,args,p,batch,arm):
    code=parent.overlay(parent.analysis.verify_training,(*parent.VERIFICATION_EDITS,(
        "    refs=p['prior']/'references'\n    ref=numeric(refs/'camera-58.npz')\n    ix=np.linspace(0,len(ref['pixels'])-1,24).astype(int)",
        "    refs=verified_phase(f,args,'reference',batch/'reference')\n"
        "    ref=numeric(refs/'L1-camera-58.npz')\n    ix=np.arange(24)"),),
        verify_illumination=parent.verify_illumination,verified_phase=verified_phase)
    receipt,history=cat.archived.bind(code,m=m)(f,args,p,batch,arm)
    cat.verify_witness(receipt['compatibility_diffuse'],f['compatibility_diffuse'])
    native,_=m.archive_receipts(p)
    old=native[m.CONTROLS[arm]]
    for key in ('photometric-indices.u32le','sampling-tapes.jsonl','gaussian-tapes.jsonl'):
        m.require(receipt['outputs'][key]==old['outputs'][key],'Gate 19 paired fitting/sampling tape differs: '+key)
    past=parent.analysis.training_history(p['completed_g16']/m.CONTROLS[arm])
    m.require([row['lr'] for row in past]==[row['lr'] for row in history]
              and receipt['geometry']=='O1' and receipt['matched_support']==f['support'],
              'Gate 19 geometry, schedule or support differs')
    return receipt,history


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight',*m.PHASES,*(f'verify-{p}' for p in m.PHASES),'analyze'))
    for flag in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+flag,required=True)
    parser.add_argument('--authorization',type=Path)
    a=parser.parse_args(); a.freeze=m.ROOT/m.FREEZE
    f=m.freeze(a.freeze,a.freeze_sha256); batch=Path(f['host_output'])
    native=a.phase in m.PHASES
    if a.phase!='preflight':
        a.authorization=Path('/authorization.json') if native else batch/'authorization.json'
    m.require(a.authorization is not None and len(a.commit)==40 and m.digest(a.authorization)==a.authorization_sha256
              and m.read(a.authorization)==m.authorization(f,a.commit,a.freeze_sha256),'Exact separate Gate 19 approval required')
    p=m.paths(f,native)
    if native:
        validate_runtime((a.authorization,*p.values()))
    m.archive_receipts(p)
    if a.phase=='preflight':
        m.require(batch.parent.is_dir() and not batch.exists(),'Fresh Gate 19 output required')
        m.g13.admit(p)
        m.archives(f,p)
        for c in m.HELD: m.archived_l1_truth(p,c)
        print(batch,f['image'],sep='\n')
        for key,value in p.items():
            if key not in m.g16.ARMS: print(f'{value}\t/inputs/{key}')
    elif native:
        if a.phase in m.ARMS: train(f,a,p)
        else: rendering(f,a,p,a.phase)
    else:
        m.require(m.digest(batch/'freeze.json')==a.freeze_sha256 and (batch/'image-id.txt').read_text().strip()==f['image'],
                  'Foreign Gate 19 batch')
        if a.phase=='analyze':
            from experiments.analyze_bell_geometry_tensor_gate19 import analyze
            for phase in m.PHASES: completed_phase(batch,phase)
            analyze(f,a,p,batch)
        else:
            phase=a.phase[7:]
            completed_phase(batch,phase)
            if phase in m.ARMS: verify_training(f,a,p,batch,phase)
            else: verify_render(f,a,p,batch,phase)
        print(f'Gate 19 {a.phase} complete')


if __name__=='__main__':
    signal.signal(signal.SIGTERM,interrupted)
    main()
