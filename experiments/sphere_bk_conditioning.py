"""Escape-step admission and one fixed-HDR B-K conditioning ablation."""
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
PROTOCOL='sphere-bk-conditioning-v1'
FREEZE='docs/protocols/SPHERE_BK_CONDITIONING_V1.freeze.json'
OUTPUT='/home/isavand/paper/evidence/sphere-bk-conditioning-v1-a85130ad16e546c0a4577782a846887f'
ARM=training.ARM
RESOURCES=dict(escape_seconds=1800,stage_seconds=1200,training_seconds=9000,held_seconds=7200,
               verify_seconds=1800,whole_seconds=22500,kill_grace=30,output_bytes=512*1024**2)
WORK={
    'escape':dict(directions=450_000_000,light_direction_slots=450_000_000,native_calls=width.DRAWS,
                  native_shadow_slots=width.DRAWS*32*1536,predictors=0),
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
    require(result['public_admission']['escape_admitted'],'Missing successful escape admission')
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


def stage(f,args,root):
    from experiments.analyze_sphere_bk_conditioning import verify_escape
    admission=verify_escape(f,args,root)
    require(admission['admitted'],'Fixed-field escape did not pass the frozen success gate')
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
            escape_verification=g.item(root/'escape-verification.json')))
    g.write(compat/'public-identity.json',g.item(compat/'public-admission.json'))


def native(f,args,phase):
    import torch
    from unittest.mock import patch
    from benchmarks.generate_bell_e11 import run_with_cleanup
    from experiments.bell_illumination_reference_gate15 import validate_runtime
    from experiments.bell_neural_material_e16 import state_hash
    from infrastructure.material_recovery_e13_evaluation import native_tensor_default
    from infrastructure.stage_sources import activate,PINS
    from infrastructure.verified_ray_backend import load
    from scientific_variants.sphere_fixed_hdr_v3 import lookup
    from scientific_variants.donut_tensor_d8 import frame,chart_q

    inp=Path('/inputs');out=Path('/outputs')
    names=f['width_freeze']['inputs'] if phase=='escape' else ('hdr.npy','geometry.npz','archive','endpoint')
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
        if phase=='escape':
            view,fields,_,geom_path,hdr_path=load_field(f,inp)
            material=fields[1]
        else:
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
        roles=('original',) if phase=='escape' else ('original','rotated')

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

        if phase=='escape':
            original,_,_,_=target_widths(f,material)
            mat=dict(material,widths_major_minor=np.column_stack((original,material['widths_major_minor'][:,1])))
            record('original_widths.npz',dict(widths=original,pixels=view['pixel_indices']))
            with width.precise_quadrature(),torch.no_grad():
                integrate('original-step',view,mat,q.tapes(torch,hdr.device))
            def tensor(x,dtype=torch.float32):
                return torch.as_tensor(x,device='cuda',dtype=dtype)
            P,N,O=(tensor(view[k]) for k in ('position','normals','outgoing'))
            basis=frame(N)
            covariance=chart_q(tensor(original[:,None],torch.float64),
                tensor(material['widths_major_minor'][:,1:],torch.float64),tensor(material['axis']),basis)
            color,metallic=(tensor(material[k]) for k in ('color','metallic'))
            with torch.no_grad(),native_tensor_default(torch),shader.environment(
                    lambda p,d:lookup(torch,hdr,d),'sphere-bk-escape-HDR'):
                for lo in range(0,width.DRAWS,width.BLOCK):
                    values=[]
                    for j in range(lo,lo+width.BLOCK):
                        torch.manual_seed(width.SEEDS['diffuse']+j);torch.cuda.manual_seed_all(width.SEEDS['diffuse']+j)
                        charge('native_calls',1);charge('native_shadow_slots',32*1536)
                        values.append(shader.shade_tensor(P,N,O,covariance,basis,color,metallic,
                                      width.SEEDS['specular']+j,True)['linear_rgb'].cpu().numpy())
                    record(f'native-{lo:04}.npz',dict(indices=np.arange(lo,lo+width.BLOCK),rgb=np.stack(values)))
        else:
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
    parser.add_argument('phase',choices=('preflight','escape','stage','train','verify-train','held','report'))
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
        _,fields,_,_,_=load_field(f)
        target_widths(f,fields[1])
        print(root)
    elif args.phase in ('escape','held'):
        native(f,args,args.phase)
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
