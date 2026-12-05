"""Single frozen official Stage II lifecycle with isolated training data."""
import argparse
import os
from pathlib import Path
import resource
import signal
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_nero_gate30 as g
from experiments import bell_nero_gate29 as previous
from infrastructure.signatures import require

if __name__=='__mp_main__':
    previous.activate_official()


def native(f,args):
    g.approval(f,args,Path('/authorization.json'))
    import torch
    import torch.utils.cpp_extension
    from importlib.metadata import version
    from infrastructure.verified_ray_backend import load
    from unittest.mock import patch
    out=Path('/outputs')
    require(out.is_dir() and not any(out.iterdir()),'Fresh Stage II phase output needed')
    phase=args.phase
    key='train' if phase=='train' else 'held'
    r=dict(**g.context(f,args),status='partial',checkpoint_loads=0,cleanup_verified=False,
           counters=dict.fromkeys(f['work'][key],0))
    receipt=out/'receipt.json'
    started=time.monotonic()

    def save_receipt():
        r['wall_seconds']=time.monotonic()-started
        temp=receipt.with_suffix('.next')
        temp.unlink(missing_ok=True)
        g.write(temp,r)
        temp.replace(receipt)

    def runtime_limit():
        return time.monotonic()-started

    def charge(name,count):
        require(type(count)==int and count>=0 and r['counters'][name]+count<=f['work'][key][name]
                and runtime_limit()<f['resources'][key+'_inner_seconds'],'Gate 30 work or time limit '+name)
        r['counters'][name]+=count

    def checkpoint_boundary():
        require(sum(p.stat().st_size for p in out.rglob('*') if p.is_file() and not p.is_symlink())<
                f['resources'][key+'_output_bytes'],'Gate 30 output size ceiling')
        save_receipt()

    def interrupted(signum,frame):
        raise InterruptedError(f'Gate 30 interrupted by signal {signum}')

    signal.signal(signal.SIGINT,interrupted)
    signal.signal(signal.SIGTERM,interrupted)
    save_receipt()
    try:
        require(os.getuid()!=0 and torch.__version__=='1.8.1+cu111' and torch.version.cuda=='11.1'
                and torch.cuda.is_available() and torch.cuda.device_count()==1
                and torch.cuda.get_device_name(0)==f['resources']['device']
                and version('open3d')=='0.16.0' and version('nvdiffrast')=='0.3.3','Frozen Stage II runtime differs')
        require(all(os.statvfs(p).f_flag&os.ST_RDONLY for p in (Path('/'),g.ROOT,Path('/inputs/official'),
                    Path('/inputs/mesh.ply'),Path('/inputs/jit'),Path('/authorization.json'))) and
                {line.split(':')[0].strip() for line in Path('/proc/net/dev').read_text().splitlines()[2:]}=={'lo'},
                'Read-only inputs and networkless runtime required')
        torch.set_num_threads(4)
        torch.set_num_interop_threads(4)
        torch.cuda.set_per_process_memory_fraction(.75)
        r['backend']=load('predicate_fp64',f['image'])
        require(r['backend']==f['backend'],'Frozen Stage II predicate backend differs')
        g.parent.shipped_official(f)
        previous.activate_official()
        previous.stage_jit_cache(f,Path('/inputs/jit'),out/'torch_extensions')
        r['jit_cache_files_verified']=len(f['jit_cache'])
        r['native_plugin_sha256']=f['jit_cache']['nvdiffrast_plugin/nvdiffrast_plugin.so']['sha256']
        from network import renderer
        from experiments.bell_nero_gate30_train import material_camera_method
        original_camera=renderer.NeROMaterialRenderer.get_human_coordinate_poses
        camera=material_camera_method(original_camera)
        with previous.official_concat_alias(torch),patch.object(renderer.NeROMaterialRenderer,'get_human_coordinate_poses',camera), \
                previous.owned_checkpoint_read(torch,r):
            if key=='train':
                from experiments.bell_nero_gate30_train import run
            else:
                from experiments.bell_nero_gate30_evaluate import run
            extra=(original_camera,) if key=='train' else ()
            run(f,args,out,r,torch,charge,checkpoint_boundary,runtime_limit,*extra)
        require(r['checkpoint_loads']==1,'Unexpected Stage II checkpoint reads')
        require(runtime_limit()<f['resources'][key+'_inner_seconds'],'Stage II finalization exceeded its deadline')
        torch.set_default_tensor_type('torch.FloatTensor')
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        root=out/'torch_extensions'
        name='nvdiffrast_plugin/nvdiffrast_plugin.so'
        g.check(root/name,f['jit_cache'][name])
        from infrastructure.stage_sources import imported_sources
        r.update(cleanup_verified=True,scientific_modules=imported_sources(g.parent.CODE_MOUNT),
                 peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
        checkpoint_boundary()
        r['artifacts']=g.parent.manifest(out,receipt)
        r['status']='complete'
    except BaseException as exc:
        r.update(status='failed',error={'type':type(exc).__name__,'message':str(exc)})
        raise
    finally:
        torch.set_default_tensor_type('torch.FloatTensor')
        save_receipt()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('preflight','stage',*g.PHASES))
    for name in ('commit','freeze-sha256','authorization-sha256'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--authorization',type=Path)
    a=p.parse_args()
    f=g.plan(a.freeze_sha256)
    if a.phase in g.PHASES[:3]:
        native(f,a)
        return
    out=Path(f['output'])
    g.approval(f,a,a.authorization or out/'authorization.json')
    from subprocess import check_output
    require(check_output(['git','rev-parse','HEAD'],cwd=g.ROOT,text=True).strip()==a.commit and
            not check_output(['git','status','--porcelain'],cwd=g.ROOT),'Gate 30 must run from its approved clean commit')
    if a.phase=='preflight':
        g.preflight(f)
    elif a.phase=='stage':
        g.stage(f,out)
    else:
        from experiments.bell_nero_gate30_evaluate import verify
        verify(f,a,out)
        return
    for v in (out,f['image'],f['rgb_root'],f['jit_cache_root']):
        print(v)
    for name in ('acquisition','oracle','gate23'):
        print(f['evaluation_inputs'][name]['root'])


if __name__=='__main__':
    main()
