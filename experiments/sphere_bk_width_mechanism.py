"""Frozen fixed-field directional roughness diagnosis on Sphere B-K."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import resource
import sys
import time
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import sphere_stage2_identifiability as parent
from experiments import sphere_stage2_hdr_quadrature as q
from experiments.run_sphere_stage2_identifiability import shader_model
from benchmarks.bell_practical_joint_gate23 import numeric
from benchmarks.donut_relighting_gate6_v1 import physical_axes
from infrastructure.signatures import require

g = parent.g
ROOT = parent.ROOT
PROTOCOL = 'sphere-bk-width-mechanism-v1'
FREEZE = 'docs/protocols/SPHERE_BK_WIDTH_MECHANISM_V1.freeze.json'
OUTPUT = '/home/isavand/paper/evidence/sphere-bk-width-mechanism-v1-c30105d0d22c47c39f79e6279f8733c4'
STEPS = (2000,4000)
OFFSETS = ((-2,-1,0,1,2), (0,-1,-2,-3,-4))
H = .01
DRAWS = 1024
BLOCK = 64
SEEDS = dict(specular=651000000,diffuse=651100000)
MAX_LEVEL = 21
TOL = dict(q.TOL,convergence_rgb_abs=.0005,convergence_relative_l2=.001)
LIMITS = dict(independent_directions=4_000_000_000,independent_light_slots=4_000_000_000,
              native_calls=2*5*DRAWS,native_shadow_slots=2*5*DRAWS*32*1536,
              native_reverse_sweeps=2*DRAWS,optimizer_updates=0,checkpoint_reads=0,retries=0)
RESOURCES = dict(native_seconds=5400,verify_seconds=1200,overall_seconds=6800,kill_grace=30,
                 GPU=0,cpus=4,memory_GiB=64,swap_GiB=0,allocator_fraction=.25,
                 pids=128,shm_GiB=2,output_bytes=512*1024**2)


def frozen(path,digest):
    f=g.read(path)
    require(g.digest(path)==digest and f['protocol']==PROTOCOL and f['output']==OUTPUT
            and f['limits']==LIMITS and f['resources']==RESOURCES and f['numerics']==numerics(),
            'Detached width diagnostic freeze')
    for name,item in f['sources'].items():
        g.check(ROOT/name,item)
    return f


def numerics():
    return dict(steps=list(STEPS),offsets=[list(a) for a in OFFSETS],step_width=H,draws=DRAWS,
                block=BLOCK,seeds=SEEDS,maximum_level=MAX_LEVEL,absolute=TOL['convergence_rgb_abs'],
                relative=TOL['convergence_relative_l2'],qmc_seeds=[list(x) for x in q.SEEDS],epsilon=.001)


def authorization(f,commit,digest):
    return dict(approved=True,source_commit=commit,freeze_sha256=digest,launches=1,execution=f)


def identity(args):
    return dict(protocol=PROTOCOL,commit=args.commit,freeze_sha256=args.freeze_sha256,
                authorization_sha256=args.authorization_sha256)


def load_inputs(f,root=None):
    def path(key):
        row=f['inputs'][key]
        return g.check(Path(row['path']) if root is None else root/key,row['identity'])

    view=numeric(path('view.npz'))
    ids=view['pixel_indices']
    require(len(ids)==32 and np.array_equal(ids,np.unique(ids)),'Wrong camera-5 panel')
    fields=[]
    for step,offsets in zip(STEPS,OFFSETS):
        z=numeric(path(f'{step}.npz'))
        require(z['hit_mask'].shape==(270,270)
                and np.array_equal(np.flatnonzero(z['hit_mask']),ids),'Detached validation field support')
        for key,original in [('position','position'),('normal','normals'),('linear_gt','linear_rgb')]:
            np.testing.assert_array_equal(z[key].reshape(-1,3)[ids],view[original].astype('f4'))
        mat=z['Q_tensor_direct'].reshape(-1,3,3)[ids]
        widths,axis,_=physical_axes(mat,view['normals'])
        require((widths[:,0]<1).all() and (widths[:,1]>=.04).all(),'Unbounded archived principal widths')
        grid=widths[:,0]+H*np.asarray(offsets)[:,None]
        require((grid>widths[:,1]).all() and (grid<1).all(),'Perturbation crosses an eigenvalue or the width bound')
        fields.append(dict(widths_major_minor=widths,axis=axis,major_grid=grid,Q_world=mat,
                           color=z['kd'].reshape(-1,3)[ids].astype('f8'),
                           metallic=z['metallic'].reshape(-1,1)[ids].astype('f8')))
    # Match exactly the FP32 target consumed by the native Charbonnier loss.
    return view,fields,view['linear_rgb'].astype('f4'),path('geometry.npz'),path('hdr.npy')


@contextmanager
def precise_quadrature():
    # Bind the unchanged convergence arithmetic to a derivative-specific tolerance.
    test=FunctionType(q.convergence.__code__,dict(q.convergence.__globals__,TOL=TOL))
    with patch.multiple(q,MAX_LEVEL=MAX_LEVEL,TOL=TOL,convergence=test):
        yield


def native_draw(torch,shader,renderer,view,field,target,draw,charge,device='cuda'):
    from scientific_variants.donut_tensor_d8 import frame,chart_q

    def tensor(x):
        return torch.as_tensor(x,device=device,dtype=torch.float32)
    positions,normals,outgoing=(tensor(view[k]) for k in ('position','normals','outgoing'))
    basis=frame(normals)
    minor=torch.as_tensor(field['widths_major_minor'][:,1:],device=device,dtype=torch.float64)
    axis,color,metallic=(tensor(field[k]) for k in ('axis','color','metallic'))
    truth=tensor(target)
    rgbs=[]
    gradient=None
    for k,widths in enumerate(field['major_grid']):
        is_base=np.array_equal(widths,field['widths_major_minor'][:,0])
        torch.manual_seed(SEEDS['diffuse']+draw)
        torch.cuda.manual_seed_all(SEEDS['diffuse']+draw)
        charge('native_calls',1)
        charge('native_shadow_slots',32*1536)
        with (torch.enable_grad() if is_base else torch.no_grad()):
            width=torch.as_tensor(widths[:,None],device=device,dtype=torch.float64).requires_grad_(is_base)
            covariance=chart_q(width,minor,axis,basis)
            out=shader.shade_tensor(positions,normals,outgoing,covariance,basis,color,metallic,
                                    SEEDS['specular']+draw,True)
            if k==0:
                diffuse=out['linear_diffuse'].detach().clone()
            else:
                require(torch.equal(diffuse,out['linear_diffuse'].detach()),'Paired diffuse tapes changed')
            rgb=out['linear_rgb']
            rgbs.append(rgb.detach().cpu().numpy())
            if is_base:
                loss=renderer.NeROMaterialRenderer.compute_rgb_loss(SimpleNamespace(cfg={'rgb_loss':'charbonier'}),rgb,truth)
                charge('native_reverse_sweeps',1)
                gradient=torch.autograd.grad(loss.sum(),width)[0][:,0].detach().cpu().numpy()
                require(np.isfinite(gradient).all(),'Nonfinite physical-width derivative')
    require(gradient is not None,'Missing base-width graph')
    return np.stack(rgbs),gradient


def native(f,args):
    import torch
    from experiments.bell_illumination_reference_gate15 import validate_runtime
    from experiments.bell_neural_material_e16 import state_hash
    from benchmarks.generate_bell_e11 import run_with_cleanup
    from infrastructure.material_recovery_e13_evaluation import native_tensor_default
    from infrastructure.stage_sources import activate,PINS
    from infrastructure.verified_ray_backend import load
    from scientific_variants.sphere_fixed_hdr_v3 import lookup

    inputs=Path('/inputs')
    out=Path('/outputs')
    validate_runtime((args.authorization,*(inputs/k for k in f['inputs'])))
    require(not (out/'receipt.json').exists(),'Consumed diagnostic output')
    start=time.monotonic()
    counters=dict.fromkeys(LIMITS,0)
    receipt=dict(identity(args),status='failed',counters=counters,outputs={},integrations={})
    size=0

    def charge(k,n):
        counters[k]+=int(n)
        require(counters[k]<=LIMITS[k] and time.monotonic()-start<RESOURCES['native_seconds']-60,
                'Width diagnostic ceiling: '+k)

    def record(name,arrays):
        nonlocal size
        path=out/name
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as stream:
            np.savez_compressed(stream,**arrays)
        identity_file=g.item(path)
        receipt['outputs'][name]=identity_file
        size+=identity_file['bytes']
        require(size<=RESOURCES['output_bytes'],'Width diagnostic output ceiling')

    def work():
        from network import renderer
        from raytracing import RayTracer

        view,fields,target,geom_path,hdr_path=load_inputs(f,inputs)
        geom=numeric(geom_path)
        tracer=RayTracer(geom['vertices'].astype('f4'),geom['faces'].astype('i4'))
        hdr=torch.from_numpy(np.load(hdr_path,allow_pickle=False)).cuda()
        env=q.EnvironmentProposal(torch,hdr)
        with precise_quadrature(),torch.no_grad():
            tapes=q.tapes(torch,hdr.device)
            for step,field in zip(STEPS,fields):
                for k,widths in enumerate(field['major_grid']):
                    name=f'{step}-{k}'
                    m={key:field[key] for key in ('widths_major_minor','axis','color','metallic')}
                    m['widths_major_minor']=np.column_stack((widths,field['widths_major_minor'][:,1]))
                    def charge_q(key,n):
                        charge('independent_directions' if key=='directions' else 'independent_light_slots',n)
                    def fetch(rows,lo,hi,rep):
                        return q.suffix(torch,view,m,rows,lo,hi,rep,env,hdr,tapes,tracer,None,('original',),charge_q)
                    names=[]
                    def capture(z):
                        key=f'ledgers/{name}/{len(names):04}.npz'
                        record(key,z);names.append(key)
                    result,gates=q.adaptive(view['pixel_indices'],fetch,capture)
                    record(f'independent/{name}.npz',result)
                    receipt['integrations'][name]=dict(ledger=names,gates=gates)
            del tapes,env
        torch.manual_seed(6033)
        torch.cuda.manual_seed_all(6033)
        shader=shader_model(torch,tracer)
        shader.select_tensor_representation('D9-T')
        shader.cuda().eval().requires_grad_(False)
        state=state_hash(shader)
        with native_tensor_default(torch),shader.environment(lambda p,d:lookup(torch,hdr,d),'fixed-width-known-HDR'):
            for step,field in zip(STEPS,fields):
                for lo in range(0,DRAWS,BLOCK):
                    rgb,ad=zip(*(native_draw(torch,shader,renderer,view,field,target,j,charge)
                                   for j in range(lo,lo+BLOCK)))
                    record(f'native/{step}-{lo:04}.npz',dict(pixels=view['pixel_indices'],
                        indices=np.arange(lo,lo+BLOCK),rgb=np.stack(rgb),ad=np.stack(ad)))
        require(state==state_hash(shader),'Diagnostic shader state changed')

    def forbidden(*a,**kw):
        raise RuntimeError('Historical checkpoint deserialization is outside this diagnostic')
    try:
        require(torch.__version__=='1.8.1+cu111' and torch.cuda.device_count()==1
                and 'A100' in torch.cuda.get_device_name(0),'Unexpected native runtime')
        torch.set_num_threads(4)
        torch.cuda.set_per_process_memory_fraction(RESOURCES['allocator_fraction'])
        require(load('predicate_fp64',f['image'])==f['backend'],'Wrong native BVH')
        activate('material',PINS['material'])
        with patch.object(torch,'load',forbidden):
            run_with_cleanup(work,torch)
        receipt['status']='complete'
    except BaseException as exc:
        receipt['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        receipt.update(seconds=time.monotonic()-start,peak_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        g.write(out/'receipt.json',receipt)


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
            'Exact separate authorization required')
    if args.phase=='preflight':
        require(not Path(OUTPUT).exists(),'Consumed output root')
        load_inputs(f)
        print(OUTPUT)
    elif args.phase=='native':
        native(f,args)
    else:
        from experiments.analyze_sphere_bk_width_mechanism import verify
        verify(f,args,Path(OUTPUT))


if __name__=='__main__':
    main()
