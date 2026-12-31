"""Complete only the seven absent C-L states after Sphere identifiability V3."""
import argparse
import resource
import sys
import time
from pathlib import Path
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.bell_practical_joint_gate23 import numeric
from experiments import sphere_stage2_identifiability as p
from experiments import sphere_stage2_hdr_quadrature as q
from experiments import sphere_stage2_held as sphere
from experiments import analyze_sphere_stage2_identifiability as analysis
from experiments.run_sphere_stage2_identifiability import context as prior_context, shader_model
from infrastructure.signatures import require, SignatureError

g = p.g
ROOT = p.ROOT
PROTOCOL = 'sphere-stage2-identifiability-v3-held-finish-v1'
FREEZE = 'docs/protocols/SPHERE_STAGE2_IDENTIFIABILITY_V3_HELD_FINISH_V1.freeze.json'
OUTPUT = '/home/isavand/paper/evidence/sphere-stage2-identifiability-v3-held-finish-v1-a42604706cef4c3aac7eb2dd55a71f9c'
SOURCE_REPORT = 'docs/results/anisotropic_geometry/stage2-identifiability-v3/execution/execution-manifest.json'
PRIOR_FREEZE = 'docs/protocols/SPHERE_STAGE2_IDENTIFIABILITY_V3.freeze.json'
CAMERAS = (40,50,60,70,80,90,100)
ROLES = p.ROLES
MISSING = tuple(f'C-L-{c}' for c in CAMERAS)
MAX_LEVEL = 21
LIMITS = dict(directions=6_000_000_000,light_direction_slots=18_000_000_000,predictors=1680,
              optimizer_updates=0,checkpoint_reads=0,retries=0,init_loads=1)
RESOURCES = dict(native_seconds=7200,verify_seconds=1800,overall_seconds=9200,kill_grace=30,
                 GPU=0,cpus=4,memory_GiB=64,swap_GiB=0,allocator_fraction=.25,
                 pids=128,shm_GiB=2,output_bytes=512*1024**2)
STOP = 'Maximum nested level fails absolute convergence'
CHOOSE18 = q.choose
CHOOSE21 = FunctionType(q.choose.__code__,dict(q.choose.__globals__,MAX_LEVEL=MAX_LEVEL))


def identity(args):
    return dict(prior_context(args),protocol=PROTOCOL)


def frozen(path,digest):
    f=g.read(path)
    require(g.digest(path)==digest and f['protocol']==PROTOCOL and f['output']==OUTPUT
            and f['limits']==LIMITS and f['resources']==RESOURCES and f['missing']==list(MISSING)
            and f['max_level']==MAX_LEVEL,
            'Detached continuation freeze')
    for name,item in f['sources'].items():
        g.check(ROOT/name,item)
    return f


def authorization(f,commit,digest):
    return dict(approved=True,source_commit=commit,freeze_sha256=digest,launches=1,execution=f)


def archive(f,mount):
    return g.read(g.check(mount/'held/receipt.json',f['parent']['held_receipt']))


def view(f,archive_root,c):
    key=f'N-A/held/view-{c}.npz'
    return numeric(g.check(archive_root/key,f['science']['panel']['archive']['held_files'][key]))


def capture(folder,receipt,name):
    return numeric(g.check(folder/name,receipt['outputs'][name]))


def historical_prefix(old,receipt):
    names=sorted(k for k in receipt['outputs'] if k.startswith('ledgers/C-L-40/'))
    return [capture(old/'held',receipt,k) for k in names]


def integrate(pixels, historical, fetch, record, stop_witness=None):
    """Replay the original controller through the saved boundary, then permit level 21."""
    position=0
    switched=False

    def read(rows,lo,hi,rep):
        nonlocal position
        if position==len(historical):
            return fetch(rows,lo,hi,rep)
        saved=historical[position]
        np.testing.assert_array_equal(rows,saved['rows'])
        require((lo,hi)==(int(saved['begin']),int(saved['end'])),'Archived prefix schedule changed')
        return saved['sums'][rep]

    def save(z):
        nonlocal position
        if position==len(historical):
            record(z)
        else:
            position+=1

    def choose(coarse,fine,levels):
        nonlocal switched
        if historical and not switched:
            try:
                return CHOOSE18(coarse,fine,levels)
            except SignatureError as exc:
                require(str(exc)==STOP and position==len(historical), 'Unexpected historical stop')
                gates,errors,_=q.comparisons(coarse,fine)
                bad=(levels==18)&(errors>q.TOL['convergence_rgb_abs'])
                require(pixels[bad].tolist()==[23350],'Historical failure support changed')
                if stop_witness is not None:
                    stop_witness(dict(pixel=23350,absolute=float(errors[bad][0]),level=18,gates=gates))
                switched=True
        return CHOOSE21(coarse,fine,levels)

    with patch.object(q,'choose',choose):
        result=q.adaptive(pixels,read,save)
    require(not historical or switched,'Historical stop not reproduced')
    return result


def replay(pixels,prefix,extension,witness=None):
    it=iter(extension)
    current=None
    def fetch(rows,lo,hi,rep):
        nonlocal current
        if rep==0:
            current=next(it)
        np.testing.assert_array_equal(rows,current['rows'])
        require((lo,hi)==(int(current['begin']),int(current['end'])),'New suffix schedule differs')
        return current['sums'][rep]
    state,gates=integrate(pixels,prefix,fetch,lambda z:None,witness)
    require(next(it,None) is None,'Unused continuation captures')
    return state,gates


def native(f,args):
    import torch
    from experiments.bell_illumination_reference_gate15 import validate_runtime
    from experiments.bell_joint_held_gate20 import validate_reloaded_map
    from experiments.bell_neural_material_e16 import state_hash
    from benchmarks.generate_bell_e11 import run_with_cleanup
    from infrastructure.stage_sources import activate,PINS
    from infrastructure.verified_ray_backend import load

    out=Path('/outputs')
    inputs=Path('/inputs')
    old, ar, panel, hdr_path, endpoint=(inputs/k for k in ('prior','archive','panel','hdr','endpoint'))
    validate_runtime((args.authorization,old/"held",ar,panel,hdr_path,endpoint))
    require(not (out/'receipt.json').exists(),'Consumed continuation output')
    parent=archive(f,old)
    original=historical_prefix(old,parent)
    start=time.monotonic()
    counters=dict.fromkeys(('directions','light_direction_slots','predictors','init_loads'),0)
    receipt=dict(identity(args),status='failed',counters=counters,outputs={},runs={})
    total_bytes=0

    def charge(k,n):
        counters[k]+=int(n)
        require(counters[k]<=LIMITS[k] and time.monotonic()-start<RESOURCES['native_seconds']-60,
                'Continuation work or time ceiling: '+k)

    def record(name,z):
        nonlocal total_bytes
        path=out/name
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as stream: np.savez_compressed(stream,**z)
        item=g.item(path);receipt['outputs'][name]=item
        total_bytes+=item['bytes']
        require(total_bytes<=RESOURCES['output_bytes'],'Continuation storage ceiling')

    def work():
        from network import field as native_field
        from raytracing import RayTracer

        science=f['science']
        geom=numeric(g.check(panel/'geometry.npz',science['panel']['files']['geometry.npz']))
        tracer=RayTracer(geom['vertices'].astype('f4'),geom['faces'].astype('i4'))
        hdr=torch.from_numpy(np.load(g.check(hdr_path,science['panel']['archive']['hdr']['identity']),
                                     allow_pickle=False)).cuda()
        e=f['parent']['endpoint']
        r=g.read(g.check(endpoint/'recovery.json',e['recovery.json']))
        state=numeric(g.check(endpoint/'step-10000/material-state.npz',e['step-10000/material-state.npz']))
        charge('init_loads',1)
        shader=shader_model(torch,tracer)
        shader.select_tensor_representation('D9-T')
        shader.cuda()
        shader.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()},strict=True)
        shader.eval().requires_grad_(False)
        require(state_hash(shader)==r['endpoint_numeric_state_sha256'],'Reloaded C-L state changed')
        def model(d):
            return native_field.MCShadingNetwork.predict_outer_lights(shader,None,d.to(torch.float32))

        g.check(endpoint/'step-10000/illumination.npz',e['step-10000/illumination.npz'])
        receipt['light_reload']=validate_reloaded_map(endpoint,r,model,torch)
        env=q.EnvironmentProposal(torch,hdr)
        with patch.object(q,'MAX_LEVEL',MAX_LEVEL):
            tape=q.tapes(torch,hdr.device)
        for c in CAMERAS:
            name=f'C-L-{c}'
            v=view(f,ar,c)
            if c==40:
                material=capture(old/'held',parent,f'material/{name}.npz')
                np.testing.assert_array_equal(material['pixel_indices'],v['pixel_indices'])
            else:
                material=sphere.predicted_field(shader,v,torch,lambda k,n:charge('predictors',n))
                record(f'material/{name}.npz',dict(pixel_indices=v['pixel_indices'],**material))
            names=[]
            def save(z):
                key=f'ledgers/{name}/{len(names):04}.npz'
                record(key,z);names.append(key)
            def fetch(rows,lo,hi,rep):
                return q.suffix(torch,v,material,rows,lo,hi,rep,env,hdr,tape,tracer,model,ROLES,charge)
            result,gates=integrate(v['pixel_indices'],original if c==40 else [],fetch,save,
                                   lambda z:receipt.update(original_stop=z))
            record(f'states/{name}.npz',result)
            receipt['runs'][name]=dict(captures=names,gates=gates)
        require(state_hash(shader)==r['endpoint_numeric_state_sha256'],'C-L state changed during held evaluation')

    def forbidden(*a,**kw):
        raise RuntimeError('Checkpoint deserialization is outside this evaluation')
    try:
        require(torch.__version__=='1.8.1+cu111' and torch.cuda.device_count()==1
                and 'A100' in torch.cuda.get_device_name(0),'Unexpected native GPU runtime')
        torch.set_num_threads(4)
        torch.cuda.set_per_process_memory_fraction(RESOURCES['allocator_fraction'])
        require(load('predicate_fp64',f['image'])==f['science']['backend'],'Wrong native BVH')
        activate('material',PINS['material'])
        with torch.no_grad(),patch.object(torch,'load',forbidden):
            run_with_cleanup(work,torch)
        receipt['status']='complete'
    except BaseException as exc:
        receipt['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        receipt.update(seconds=time.monotonic()-start,peak_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                       optimizer_updates=0,checkpoint_reads=0)
        g.write(out/'receipt.json',receipt)


def parent_data(f):
    old=Path(f['parent']['root'])
    pf=g.read(g.check(old/'freeze.json',f['parent']['files']['freeze.json']))
    for name,item in f['parent']['files'].items():
        g.check(old/name,item)
    require({k:pf[k] for k in f['science']}==f['science'],'Historic scientific definitions changed')
    report=g.read(g.check(ROOT/SOURCE_REPORT,f['parent']['manifest']))
    previous=SimpleNamespace(**{k:report[k] for k in ('commit','freeze_sha256','authorization_sha256')})
    receipt=archive(f,old)
    require(all(receipt.get(k)==v for k,v in prior_context(previous).items())
            and receipt['status']=='failed' and receipt['error']=='SignatureError: '+STOP
            and receipt['checkpoint_reads']==receipt['updates']==0,'Wrong prior held stop')
    expected={f'{a}-{c}' for a in p.ARMS for c in p.pair.HELD}
    require(set(receipt['runs'])==expected-set(MISSING),'Historic converged inventory differs')
    endpoints={}
    for arm in p.ARMS:
        require((old/f'{arm}-verify-train-exit-code.txt').read_text().strip()=='0',
                'Unverified V3 endpoint')
        path=old/arm/'Final-Ambient-Joint/recovery.json'
        endpoints[arm]=g.read(g.check(path,report['training'][arm]['receipt']))
        require(all(endpoints[arm].get(k)==v for k,v in prior_context(previous).items())
                and endpoints[arm]['optimizer_returns']==10000,'Unverified training identity')
        for name in ('step-10000/material-state.npz','step-10000/illumination.npz'):
            g.check(old/'endpoints'/arm/name,endpoints[arm]['outputs'][name])
    for name,item in f['parent']['endpoint'].items():
        g.check(old/'endpoints/C-L'/name,item)
    return old,receipt,endpoints


def verify(f,args,root):
    require((root/'native-exit-code.txt').read_text().strip()=='0'
            and (root/'container-absent.txt').read_text().strip()=='absent','Native continuation incomplete')
    old,parent,endpoints=parent_data(f)
    receipt=g.read(root/'receipt.json')
    require(all(receipt.get(k)==v for k,v in identity(args).items()) and receipt['status']=='complete'
            and receipt['optimizer_updates']==receipt['checkpoint_reads']==0
            and set(receipt['runs'])==set(MISSING)
            and receipt['light_reload']['passed'],'Detached native completion')
    require(set(receipt['outputs'])=={z.relative_to(root).as_posix() for z in root.rglob('*.npz')},
            'Unexpected output inventory')
    ar=Path(f['science']['panel']['archive']['held_root'])
    old_prefix=historical_prefix(old,parent)
    states={}
    for name,entry in parent['runs'].items():
        c=int(name.rsplit('-',1)[1])
        pixels=view(f,ar,c)['pixel_indices']
        captures=[capture(old/'held',parent,k) for k in entry['captures']]
        state,gates=q.replay(pixels,captures)
        saved=capture(old/'held',parent,f'states/{name}.npz')
        for key,a in state.items(): np.testing.assert_array_equal(saved[key],a)
        analysis.compare_nested(gates,entry['gates'])
        states[name]=state

    directions=0
    predictors=0
    stop=[]
    for name in MISSING:
        c=int(name.rsplit('-',1)[1])
        pixels=view(f,ar,c)['pixel_indices']
        entry=receipt['runs'][name]
        captures=[capture(root,receipt,k) for k in entry['captures']]
        state,gates=replay(pixels,old_prefix if c==40 else [],captures,stop.append)
        saved=capture(root,receipt,f'states/{name}.npz')
        for key,a in state.items(): np.testing.assert_array_equal(saved[key],a)
        analysis.compare_nested(gates,entry['gates'])
        directions+=sum(8*len(z['rows'])*(int(z['end'])-int(z['begin'])) for z in captures)
        if c!=40: predictors+=len(pixels)
        states[name]=state
    require(len(stop)==1,'Missing reproduced original convergence failure')
    analysis.compare_nested(stop[0],receipt['original_stop'])
    np.testing.assert_allclose(stop[0]['absolute'],.0037507693560621114,rtol=0,atol=2e-12)
    corrected=states['C-L-40']
    row=int(np.searchsorted(corrected['pixels'],23350))
    _,errors,_=q.comparisons(corrected['coarse_replicates'],corrected['fine_replicates'])
    after=dict(pixel=23350,absolute=float(errors[row]),level=int(corrected['levels'][row]))
    require(after['level']>18 and after['absolute']<=q.TOL['convergence_rgb_abs'],
            'Continuation did not resolve the original pixel')
    expected=dict(directions=directions,light_direction_slots=3*directions,predictors=predictors,init_loads=1)
    require(receipt['counters']==expected and all(n<=LIMITS[k] for k,n in expected.items()),
            'Continuation work counters differ')

    def material(key):
        folder,r=(root,receipt) if key in receipt['outputs'] else (old/'held',parent)
        z=capture(folder,r,key)
        case=Path(key).stem
        np.testing.assert_array_equal(z['pixel_indices'],states[case]['pixels'])
        return z

    common_trajectory=f['science']
    provenance=dict(identity(args),original_held_receipt=f['parent']['held_receipt'],
                    continuation_receipt=g.item(root/'receipt.json'),held_counters=expected,
                    original_stop=stop[0],corrected_pixel=after,
                    reused_states=len(parent['runs']),new_states=len(MISSING))
    # Verify the trajectory arrays consumed by the shared scoring code against the
    # original native receipts. The published endpoint files were checked separately.
    for arm,r in endpoints.items():
        folder=old/arm/'Final-Ambient-Joint'
        for s in analysis.STEPS:
            for suffix in ('illumination.npz','camera-5/materials.npz','metrics.json'):
                key=f'step-{s:05d}/{suffix}'
                g.check(folder/key,r['outputs'][key])
    analysis.score_held(common_trajectory,old,root,endpoints,states,material,provenance)
    summary=g.read(root/'summary.json')
    b=summary['arms']
    physical=b['B-K']['physical']
    base_n=physical['relative_Q']['n']
    novel=summary['contrasts']['rotated_Beckmann_RMSE']
    with (root/'REPORT.md').open('a') as stream:
        stream.write(
            '\n## Interpretation\n\n'
            f'Camera 40 pixel 23350 converged at level {after["level"]}, with maximum absolute '
            f'component difference {after["absolute"]:.6g} versus {stop[0]["absolute"]:.6g} at the original stop.\n\n'
            f'B-K reached the major-width saturation threshold at {physical["major_saturated"]}/{base_n} observations '
            'under matched data and known light. This rules out a need for learned illumination or target-family '
            'mismatch to produce upper-width saturation in this history. The result leaves the training objective, '
            'sampling, parameterization and optimizer as candidate mechanisms.\n\n'
            f'Learning the illumination changed novel-HDR RGB RMSE by {novel["learned_effect_B"]:+.6f} '
            f'with Beckmann targets and {novel["learned_effect_C"]:+.6f} with Cycles targets. '
            'These contrasts characterize the fixed single-seed recipes on the shared support. The Cycles contrast '
            'combines several transport differences.\n')
    g.write(root/'verification.json',dict(provenance,summary=g.item(root/'summary.json'),
            report=g.item(root/'REPORT.md'),figure=g.item(root/'comparison.png')))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','native','verify'))
    for name in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--authorization',type=Path,required=True)
    args=parser.parse_args()
    f=frozen(ROOT/FREEZE,args.freeze_sha256)
    require(g.digest(args.authorization)==args.authorization_sha256
            and g.read(args.authorization)==authorization(f,args.commit,args.freeze_sha256),
            'Exact held-only authorization required')
    if args.phase=='preflight':
        require(not Path(OUTPUT).exists(),'Consumed output root')
        parent_data(f)
        print(OUTPUT)
    elif args.phase=='native':
        native(f,args)
    else:
        verify(f,args,Path(OUTPUT))


if __name__=='__main__':
    main()
