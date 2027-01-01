"""Bounded two-arm uniform Sphere recovery on the admitted B-K acquisition."""
import argparse
from hashlib import sha256
from pathlib import Path
import resource
import sys
import time
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.bell_practical_joint_gate23 import numeric
from experiments import analyze_sphere_stage2_identifiability as metrics
from experiments import sphere_stage2_hdr_quadrature as q
from experiments import train_sphere_uniform_width as uniform
from experiments.run_sphere_stage2_identifiability import authored, selected, shader_model
from experiments.sphere_bk_conditioning import width, g, ROOT
from infrastructure.signatures import require

PROTOCOL='sphere-uniform-width-v1'
FREEZE='docs/protocols/SPHERE_UNIFORM_WIDTH_V1.freeze.json'
OUTPUT='/home/isavand/paper/evidence/sphere-uniform-width-v1-241fb804fc444290a90bb4fa6355cbb'
ROLES=('original','rotated')
RESOURCES=dict(stage_seconds=1200,train_seconds=4800,verify_train_seconds=600,held_seconds=3600,
               report_seconds=1200,whole_seconds=12000,kill_grace=30,output_bytes=512*1024**2)
TRAIN_WORK=dict(updates=uniform.STEPS,exposures=uniform.STEPS*uniform.BATCH,
                native_calls=uniform.STEPS+len(uniform.VALIDATION_STEPS)*uniform.DRAW_COUNT,
                native_shadow_slots=(uniform.STEPS*uniform.BATCH+len(uniform.VALIDATION_STEPS)*uniform.DRAW_COUNT*32)*1536)
HELD_WORK=dict(directions=4_000_000_000,light_direction_slots=8_000_000_000)
CHECKPOINT_READS=0


def identity(args):
    return dict(protocol=PROTOCOL,commit=args.commit,freeze_sha256=args.freeze_sha256,
                authorization_sha256=args.authorization_sha256)


def authorization(f,commit,digest):
    return dict(approved=True,source_commit=commit,freeze_sha256=digest,launches=1,execution=f)


def frozen(path,digest):
    f=g.read(path)
    require(g.digest(path)==digest and f['protocol']==PROTOCOL and f['output']==OUTPUT
            and f['training_work_per_arm']==TRAIN_WORK and f['held_work_per_arm']==HELD_WORK
            and f['resources']==RESOURCES and f['arms']==list(uniform.ARMS)
            and f['checkpoint_reads']==CHECKPOINT_READS and f['initial_widths']==list(uniform.INITIAL)
            and f['ordered_bounds']==list(uniform.BOUNDS) and f['train_seed']==uniform.SEED
            and f['training_tape']==uniform.TRAIN_TAPE and f['evaluation_tape']==uniform.EVAL_TAPE
            and f['validation_steps']==list(uniform.VALIDATION_STEPS)
            and f['validation_draws']==uniform.DRAW_COUNT and f['held_max_level']==21
            and f['initial_base_color']==[.5,.5,.5] and f['initial_metallicity']==.5
            and f['retries']==0,'Detached uniform experiment freeze')
    for name,item in f['sources'].items():
        g.check(ROOT/name,item)
    return f


def arrays_identity(z):
    return {k:dict(shape=list(v.shape),dtype=v.dtype.str,sha256=sha256(v.tobytes()).hexdigest())
            for k,v in sorted(z.items())}


def collect(f):
    baseline=Path(f['baseline']['root'])
    mesh_path=baseline/'data/beckmann/geometry.npz'
    g.check(mesh_path,f['geometry_identity'])
    panel=Path(f['panel']['path'])
    groups={'fit':[],'val':[]}
    for c in width.parent.TRAINING_CAMERAS:
        group,folder=('fit','fitting') if c in width.parent.pair.FIT else ('val','evaluation')
        key=f'{folder}/{c}.npz'
        data=numeric(g.check(baseline/'data/beckmann'/key,f['baseline']['data_files'][key]))
        witness=selected(panel,f,c)
        for k in ('position','normals','outgoing','pixel_indices'):
            np.testing.assert_array_equal(data[k],witness[k])
        axis=authored(witness)['axis']
        require(np.allclose(np.linalg.norm(axis,axis=1),1,atol=2e-6,rtol=0)
                and np.max(abs((axis*data['normals']).sum(1)))<=2e-6,'Invalid authored director')
        groups[group].append({k:np.ascontiguousarray(axis if k=='axis' else data[k],dtype='<f4')
                              for k in uniform.KEYS})
    return {f'{group}_{k}':np.concatenate([v[k] for v in views]) for group,views in groups.items() for k in uniform.KEYS}


def inputs(f,root):
    payload=collect(f)
    require(arrays_identity(payload)==f['fit_payload'],'Uniform training data drift')
    with (root/'fit.npz').open('xb') as stream:
        np.savez_compressed(stream,**payload)


def read_payload(f,path):
    payload=numeric(path)
    require(arrays_identity(payload)==f['fit_payload'],'Detached fitting-only payload')
    return payload


def fixed_field(view,row):
    axis=authored(view)['axis']
    n=len(axis)
    w=np.repeat(np.asarray(row['widths'],dtype=np.float64)[None],n,axis=0)
    color=np.repeat(np.asarray(row['color'],dtype=np.float64)[None],n,axis=0)
    return dict(axis=axis,widths_major_minor=w,color=color,metallic=np.full((n,1),row['metallic']),
                Q_world=metrics.tensor_from_axes(w,axis,view['normals']))


def scan(folder):
    files={path.relative_to(folder).as_posix():g.item(path) for path in folder.rglob('*')
           if path.is_file() and path.name!='receipt.json'}
    require(sum(x['bytes'] for x in files.values())<=RESOURCES['output_bytes'],'Output budget exceeded')
    return files


def native(f,args,phase):
    import torch
    from benchmarks.generate_bell_e11 import run_with_cleanup
    from experiments.bell_illumination_reference_gate15 import validate_runtime
    from infrastructure.stage_sources import activate,PINS
    from infrastructure.verified_ray_backend import load

    inp,out=Path('/inputs'),Path('/outputs')
    parts=('fit.npz',) if phase=='train' else ('archive','D9.json','Physical.json')
    validate_runtime((args.authorization,inp/'geometry.npz',inp/'hdr.npy',*(inp/x for x in parts)))
    require(not any(out.iterdir()),'Native output must be fresh')
    require(torch.__version__=='1.8.1+cu111' and torch.cuda.device_count()==1
            and 'A100' in torch.cuda.get_device_name(0),'Wrong GPU runtime')
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.25)
    require(load('predicate_fp64',f['image'])==f['backend'],'Wrong visibility backend')
    activate('material',PINS['material'])
    started=time.monotonic()
    r=dict(identity(args),phase=phase,status='failed',arms={},checkpoint_reads=0)

    def work():
        from raytracing import RayTracer

        geometry=numeric(g.check(inp/'geometry.npz',f['geometry_identity']))
        tracer=RayTracer(geometry['vertices'].astype('f4'),geometry['faces'].astype('i4'))
        hdr=torch.from_numpy(np.load(g.check(inp/'hdr.npy',f['panel']['archive']['hdr']['identity']),
                                     allow_pickle=False)).cuda()
        if phase=='train':
            train(f,torch,tracer,hdr,inp,out,r)
        else:
            held(f,args,torch,tracer,hdr,inp,out,r)

    def forbidden(*args,**kwargs):
        raise RuntimeError('Checkpoint deserialization is outside the uniform diagnostic')

    try:
        with patch.object(torch,'load',forbidden):
            run_with_cleanup(work,torch)
        r['status']='complete'
    except BaseException as exc:
        r['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        r.update(seconds=time.monotonic()-started,peak_GPU_bytes=torch.cuda.max_memory_allocated(),
                 peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,outputs=scan(out))
        g.write(out/'receipt.json',r)


def train(f,torch,tracer,hdr,inp,out,r):
    from network.renderer import NeROMaterialRenderer
    from experiments.train_bell_tensor_gate16 import TensorSamplingAudit
    from infrastructure.material_recovery_e13_evaluation import native_tensor_default
    from scientific_variants.sphere_fixed_hdr_v3 import lookup

    z=read_payload(f,inp/'fit.npz')
    fit,val=({k:torch.from_numpy(z[f'{group}_{k}']).cuda() for k in uniform.KEYS} for group in ('fit','val'))
    shader=shader_model(torch,tracer)
    shader.select_tensor_representation('D9-T')
    shader.cuda().requires_grad_(False).train()
    for arm in uniform.ARMS:
        dst=out/arm
        dst.mkdir()
        witness=r['arms'][arm]=dict(native_calls=0,native_shadow_slots=0)
        audit=TensorSamplingAudit(dst,uniform.TRAIN_TAPE)
        t0=time.monotonic()

        def charge(n):
            witness['native_calls']+=1
            witness['native_shadow_slots']+=n*1536
            require(all(witness[k]<=TRAIN_WORK[k] for k in ('native_calls','native_shadow_slots')),
                    'Native training work exceeded')

        with native_tensor_default(torch),shader.environment(lambda p,d:lookup(torch,hdr,d),'uniform-width-fixed-HDR'):
            trajectory=uniform.run_arm(torch,shader,NeROMaterialRenderer,fit,val,arm,dst,audit,charge)
        audit.close()
        witness.update(seconds=time.monotonic()-t0,updates=uniform.STEPS,exposures=uniform.STEPS*uniform.BATCH)
        g.write(dst/'trajectory.json',trajectory)
        require(all(witness[k]==v for k,v in TRAIN_WORK.items()),'Training work differs from freeze')


def held(f,args,torch,tracer,hdr,inp,out,r):
    env=q.EnvironmentProposal(torch,hdr)
    tapes=q.tapes(torch,hdr.device)
    for arm in uniform.ARMS:
        admission=g.read(inp/f'{arm}.json')
        require(all(admission.get(k)==v for k,v in identity(args).items()) and admission['arm']==arm,
                'Foreign uniform endpoint')
        material=admission['endpoint']
        run=r['arms'][arm]=dict(counters=dict.fromkeys(HELD_WORK,0),cases={},endpoint=g.item(inp/f'{arm}.json'))

        def charge(k,n):
            run['counters'][k]+=int(n)
            require(run['counters'][k]<=HELD_WORK[k],'Held work exceeded')

        with torch.no_grad(),patch.object(q,'MAX_LEVEL',f['held_max_level']):
            for camera in width.parent.pair.HELD:
                key=f'N-A/held/view-{camera}.npz'
                view=numeric(g.check(inp/'archive'/key,f['panel']['archive']['held_files'][key]))
                field=fixed_field(view,material)
                paths=[]

                def fetch(rows,lo,hi,rep):
                    return q.suffix(torch,view,field,rows,lo,hi,rep,env,hdr,tapes,tracer,None,ROLES,charge)

                def save(z):
                    rel=f'{arm}/ledgers/{camera}/{len(paths):04}.npz'
                    path=out/rel
                    path.parent.mkdir(parents=True,exist_ok=True)
                    with path.open('xb') as stream:
                        np.savez_compressed(stream,**z)
                    paths.append(rel)

                state,gates=q.adaptive(view['pixel_indices'],fetch,save)
                dest=out/arm/'states'/f'{camera}.npz'
                dest.parent.mkdir(exist_ok=True)
                with dest.open('xb') as stream:
                    np.savez_compressed(stream,**state)
                run['cases'][str(camera)]=dict(paths=paths,gates=gates)


def main():
    from experiments import analyze_sphere_uniform_width as analysis

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','stage','train','verify-train','held','report'))
    for name in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--authorization',type=Path,required=True)
    args=parser.parse_args()
    f=frozen(ROOT/FREEZE,args.freeze_sha256)
    require(g.digest(args.authorization)==args.authorization_sha256
            and g.read(args.authorization)==authorization(f,args.commit,args.freeze_sha256),'Exact authorization required')
    root=Path(OUTPUT)
    if args.phase=='preflight':
        require(not root.exists(),'Consumed output path')
        require(arrays_identity(collect(f))==f['fit_payload'],'Preflight input identity differs')
        archive=f['panel']['archive']
        g.check(Path(archive['hdr']['path']),archive['hdr']['identity'])
        for camera in width.parent.pair.HELD:
            for capture in ('view','oracle'):
                key=f'N-A/held/{capture}-{camera}.npz'
                g.check(Path(archive['held_root'])/key,archive['held_files'][key])
        print(root)
    elif args.phase=='stage':
        inputs(f,root)
    elif args.phase in ('train','held'):
        native(f,args,args.phase)
    elif args.phase=='verify-train':
        analysis.verify_train(f,args,root)
    else:
        analysis.report(f,args,root)


if __name__=='__main__':
    main()
