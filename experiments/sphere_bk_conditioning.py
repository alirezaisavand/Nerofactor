"""Train and evaluate B-P after the verified V1 escape-step admission."""
import argparse
from pathlib import Path
from shutil import copyfile
import sys
import time
from types import FunctionType, SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.bell_practical_joint_gate23 import numeric
from experiments import sphere_bk_width_mechanism as width
from experiments import sphere_stage2_hdr_quadrature as q
from experiments import sphere_stage2_held as sphere
from experiments import train_sphere_bk_conditioning as training
from experiments.run_sphere_stage2_identifiability import shader_model, training_plan
from scientific_variants import sphere_spectral_conditioning as spectral
from infrastructure.signatures import require

g=width.g
ROOT=width.ROOT
PROTOCOL='sphere-bk-conditioning-v2'
FREEZE='docs/protocols/SPHERE_BK_CONDITIONING_V2.freeze.json'
OUTPUT='/home/isavand/paper/evidence/sphere-bk-conditioning-v2-f1a0246bab094026b71a84b18a04839a'
ARM=training.ARM
RESOURCES=dict(stage_seconds=1200,training_seconds=9000,held_seconds=7200,
               verify_seconds=1800,whole_seconds=20700,kill_grace=30,output_bytes=512*1024**2)
WORK={
    'held':dict(directions=4_000_000_000,light_direction_slots=8_000_000_000,native_calls=0,
                native_shadow_slots=0,predictors=2800),
}


def identity(args):
    return dict(protocol=PROTOCOL,commit=args.commit,freeze_sha256=args.freeze_sha256,
                authorization_sha256=args.authorization_sha256)


def bound_training(f,args,data,public):
    bind=FunctionType(training_plan.__code__,
          dict(training_plan.__globals__,context=identity,plan=SimpleNamespace(
               ARMS={ARM:('beckmann','fixed')},PANEL_PER_CAMERA=32,pair=width.parent.pair,
               TRAINING_CAMERAS=width.parent.TRAINING_CAMERAS)))
    result=bind(f,args,ARM,data,public)
    public_record=result['public_admission']
    escape=f['escape_admission']
    require(public_record['escape_admitted'] is True
            and public_record['escape_verification']==escape['files']['escape-verification.json']
            and all(public_record['escape_origin'][k]==escape[k]
                    for k in ('protocol','commit','freeze_sha256','authorization_sha256')),
            'Missing authenticated V1 escape admission')
    return result


def frozen(path,digest):
    f=g.read(path)
    require(g.digest(path)==digest and f['protocol']==PROTOCOL and f['output']==OUTPUT
            and f['phase_resources']==RESOURCES and f['phase_work']==WORK
            and f['intervention']==intervention(), 'Detached conditioning freeze')
    for name,item in f['sources'].items():
        g.check(ROOT/name,item)
    return f


def intervention():
    return dict(knee=spectral.KNEE,scale=spectral.SCALE,cap=spectral.CAP,adam_eps=spectral.ADAM_EPS,
                native_nonharm_upper=.02*np.sqrt(.001),optimizer_updates=10000)


def authorization(f,commit,digest):
    return dict(approved=True,source_commit=commit,freeze_sha256=digest,launches=1,execution=f)


def load_field(f,root=None):
    return width.load_inputs(f['width_freeze'],root)


def target_widths(f,field):
    w=field['widths_major_minor'][:,0]
    original,physical,z,J=spectral.escape_steps(w,f['escape']['signed_slope'],f['escape']['learning_rate'])
    require(f['escape']['signed_slope']>0 and np.all(physical>field['widths_major_minor'][:,1])
            and np.array_equal(physical,field['major_grid'][1]),'Escape does not match the archived inward candidate')
    return original,physical,z,J


def admitted_escape(f):
    binding=f['escape_admission']
    root=Path(binding['root'])
    for name,item in binding['files'].items():
        g.check(root/name,item)
    evidence=g.read(root/'escape-verification.json')
    receipt=g.read(root/'escape/receipt.json')
    keys=('protocol','commit','freeze_sha256','authorization_sha256')
    require(all(evidence[k]==receipt[k]==binding[k] for k in keys)
            and evidence['admitted'] is True and receipt['status']=='complete'
            and receipt['phase']=='escape' and evidence['receipt']==binding['files']['escape/receipt.json']
            and (root/'escape-exit-code.txt').read_text().strip()=='0'
            and (root/'escape-stage-exit-code.txt').read_text().strip()=='0'
            and (root/'escape-container-absent.txt').read_text().strip()=='absent',
            'V1 escape admission is incomplete or detached')
    return root/'escape-verification.json'


def stage(f,args,root):
    evidence=admitted_escape(f)
    copyfile(evidence,root/'escape-verification.json')
    g.check(root/'escape-verification.json',f['escape_admission']['files']['escape-verification.json'])
    for rel,item in f['baseline']['data_files'].items():
        old=Path(f['baseline']['root'])/'data/beckmann'/rel
        dest=root/'data/beckmann'/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        copyfile(g.check(old,item),dest)
        g.check(dest,item)
    old=Path(f['baseline']['root'])
    a=g.read(g.check(old/'data/beckmann/admission.json',f['baseline']['data_admission']))
    public=g.read(g.check(old/'compatibility/public-admission.json',f['baseline']['public_admission']))
    require(a['files']==f['baseline']['data_files'] and public['reference_receipt']==a['reference_receipt'],
            'Detached B-K observation or compatibility binding')
    g.write(root/'data/beckmann/admission.json',dict(a,**identity(args)))
    compat=root/'compatibility';compat.mkdir()
    g.write(compat/'public-admission.json',dict(public,**identity(args),escape_admitted=True,
            escape_verification=g.item(root/'escape-verification.json'),
            escape_origin={k:f['escape_admission'][k] for k in
                           ('protocol','commit','freeze_sha256','authorization_sha256')}))
    g.write(compat/'public-identity.json',g.item(compat/'public-admission.json'))


def native(f,args):
    phase='held'
    import torch
    from unittest.mock import patch
    from benchmarks.generate_bell_e11 import run_with_cleanup
    from experiments.bell_illumination_reference_gate15 import validate_runtime
    from experiments.bell_neural_material_e16 import state_hash
    from infrastructure.stage_sources import activate,PINS
    from infrastructure.verified_ray_backend import load

    inp=Path('/inputs');out=Path('/outputs')
    names=('hdr.npy','geometry.npz','archive','endpoint')
    validate_runtime((args.authorization,*(inp/k for k in names)))
    require(not (out/'receipt.json').exists(),'Consumed native output')
    start=time.monotonic()
    cap=WORK[phase]
    counts=dict.fromkeys(cap,0)
    r=dict(identity(args),phase=phase,status='failed',outputs={},cases={},counters=counts,
           optimizer_updates=0,checkpoint_reads=0)
    total=0

    def charge(k,n):
        counts[k]+=int(n)
        require(counts[k]<=cap[k] and time.monotonic()-start<RESOURCES[f'{phase}_seconds']-60,
                'Native work or time cap exceeded: '+k)

    def record(name,z):
        nonlocal total
        path=out/name;path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as stream: np.savez_compressed(stream,**z)
        r['outputs'][name]=g.item(path);total+=r['outputs'][name]['bytes']
        require(total<=RESOURCES['output_bytes'],'Native output ceiling')

    def work():
        from raytracing import RayTracer
        geom_path=g.check(inp/'geometry.npz',f['width_freeze']['inputs']['geometry.npz']['identity'])
        hdr_path=g.check(inp/'hdr.npy',f['width_freeze']['inputs']['hdr.npy']['identity'])
        mesh=numeric(geom_path)
        tracer=RayTracer(mesh['vertices'].astype('f4'),mesh['faces'].astype('i4'))
        hdr=torch.from_numpy(np.load(hdr_path,allow_pickle=False)).cuda()
        env=q.EnvironmentProposal(torch,hdr)
        torch.manual_seed(6033);torch.cuda.manual_seed_all(6033)
        shader=shader_model(torch,tracer)
        shader.select_tensor_representation('D9-T')
        shader.cuda().eval().requires_grad_(False)
        roles=('original','rotated')

        def integrate(name,v,mat,tapes):
            paths=[]
            def fetch(rows,lo,hi,rep):
                def account(k,n):
                    charge(k,n)
                return q.suffix(torch,v,mat,rows,lo,hi,rep,env,hdr,tapes,tracer,None,roles,account)
            def save(z):
                path=f'ledgers/{name}/{len(paths):04}.npz'
                record(path,z);paths.append(path)
            result,gates=q.adaptive(v['pixel_indices'],fetch,save)
            record(f'states/{name}.npz',result)
            r['cases'][name]=dict(paths=paths,gates=gates)

        endpoint=inp/'endpoint'
        verified=g.read(endpoint/'admitted.json')
        require(all(verified.get(k)==v for k,v in identity(args).items()),'Foreign ablation endpoint')
        receipt=g.read(g.check(endpoint/'recovery.json',verified['receipt']))
        path='step-10000/material-state.npz'
        state=numeric(g.check(endpoint/path,receipt['outputs'][path]))
        shader.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()},strict=True)
        require(state_hash(shader)==receipt['endpoint_numeric_state_sha256'],'Numeric endpoint identity changed')
        with torch.no_grad():
            with patch.object(q,'MAX_LEVEL',21):
                tapes=q.tapes(torch,hdr.device)
                for camera in width.parent.pair.HELD:
                    key=f'N-A/held/view-{camera}.npz'
                    v=numeric(g.check(inp/'archive'/key,f['panel']['archive']['held_files'][key]))
                    mat=sphere.predicted_field(shader,v,torch,lambda _,n:charge('predictors',n))
                    record(f'material/{camera}.npz',dict(pixel_indices=v['pixel_indices'],**mat))
                    integrate(str(camera),v,mat,tapes)
        require(state_hash(shader)==receipt['endpoint_numeric_state_sha256'],'Held endpoint state changed')

    def forbidden(*a,**kw):
        raise RuntimeError('Checkpoint deserialization forbidden outside the owned training roundtrips')
    try:
        require(torch.__version__=='1.8.1+cu111' and torch.cuda.device_count()==1
                and 'A100' in torch.cuda.get_device_name(0),'Unexpected GPU runtime')
        torch.set_num_threads(4)
        torch.cuda.set_per_process_memory_fraction(.25)
        require(load('predicate_fp64',f['image'])==f['backend'],'Wrong native BVH')
        activate('material',PINS['material'])
        with patch.object(torch,'load',forbidden):
            run_with_cleanup(work,torch)
        r['status']='complete'
    except BaseException as exc:
        r['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        r['seconds']=time.monotonic()-start
        g.write(out/'receipt.json',r)


def main():
    from experiments import analyze_sphere_bk_conditioning as analysis

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','stage','train','verify-train','held','report'))
    for name in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--authorization',type=Path,required=True)
    args=parser.parse_args()
    args.freeze=ROOT/FREEZE
    f=frozen(args.freeze,args.freeze_sha256)
    require(g.digest(args.authorization)==args.authorization_sha256
            and g.read(args.authorization)==authorization(f,args.commit,args.freeze_sha256),
            'Exact separate authorization required')
    root=Path(OUTPUT)
    if args.phase=='preflight':
        require(not root.exists(),'Consumed output root')
        admitted_escape(f)
        print(root)
    elif args.phase=='held':
        native(f,args)
    elif args.phase=='stage':
        stage(f,args,root)
    elif args.phase=='train':
        inputs={k:Path('/inputs')/k for k in ('data','compatibility')}
        training.execute(bound_training(f,args,inputs['data'],inputs['compatibility']),args,inputs,frozen)
    elif args.phase=='verify-train':
        analysis.verify_training(f,args,root)
    else:
        analysis.report(f,args,root)


if __name__=='__main__':
    main()
