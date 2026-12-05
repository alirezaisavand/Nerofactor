"""Single approved Stage I history, endpoint capture and file-only verification."""
import argparse
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
import resource
from shutil import copy2
import signal
import sys
import time
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_nero_gate29 as g
from infrastructure.signatures import require
from infrastructure.stage_sources import StageFinder, PREFIXES, imported_sources


def activate_official():
    root=g.CODE_MOUNT
    require(not any(name.split('.')[0] in PREFIXES for name in sys.modules),
            'Foreign scientific namespace entered the official worker')
    sys.meta_path.insert(0,StageFinder(root))
    sys.path.insert(0,str(root))


if __name__=='__mp_main__':
    activate_official()


@contextmanager
def owned_checkpoint_read(torch, report):
    """One explicitly opened read window per native phase."""
    load=torch.load
    def checked(path,*args,**kwargs):
        expected=report.get('checkpoint_window')
        require(expected is not None and kwargs.get('map_location')=='cpu' and report['checkpoint_loads']==0
                and callable(getattr(path,'fileno',None)) and
                os.path.samestat(os.fstat(path.fileno()),Path(expected).stat()),
                'Unauthorized NeRO checkpoint read')
        report['checkpoint_loads']+=1
        return load(path,*args,**kwargs)
    with patch.object(torch,'load',checked):
        yield


def official_concat_alias(torch):
    """Expose the upstream spelling of cat on the pinned pre-alias Torch."""
    return nullcontext() if hasattr(torch,'concat') else patch.object(torch,'concat',torch.cat,create=True)


def stage_jit_cache(f, source, destination):
    """Preserve the mtimes Ninja uses to recognize the accepted build cache."""
    mtimes=f['jit_cache_mtime_ns']
    require(mtimes.keys()==f['jit_cache'].keys(),'Incomplete NeRO cache timestamps')
    for name,identity in f['jit_cache'].items():
        src=g.check(source/name,identity)
        require(src.stat().st_mtime_ns==mtimes[name],'NeRO source cache timestamp differs: '+name)
        dst=destination/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        copy2(src,dst)
        g.check(dst,identity)
        require(dst.stat().st_mtime_ns==mtimes[name],'NeRO copied cache timestamp differs: '+name)


def native(f,args):
    g.approval(f,args,Path('/authorization.json'))
    from importlib.metadata import version
    import torch
    import torch.utils.cpp_extension
    out=Path('/outputs')
    require(out.is_dir() and not any(out.iterdir()),'NeRO phase output must be fresh')
    r=dict(**g.context(f,args,args.phase),status='partial',checkpoint_loads=0,cleanup_verified=False)
    active=args.phase
    receipt=out/('training.json' if active=='train' else 'evaluation.json')
    start=time.monotonic()

    def progress():
        r['wall_seconds']=time.monotonic()-start
        temp=receipt.with_suffix('.next')
        temp.unlink(missing_ok=True)
        g.write(temp,r)
        temp.replace(receipt)

    def budget(first=False):
        limits=f['resources']
        elapsed=time.monotonic()-start
        require(elapsed<limits[active+'_inner_seconds'] and
                (not first or elapsed<limits['first_checkpoint_seconds']),'NeRO wall ceiling')
        count=sum(p.stat().st_size for p in out.rglob('*') if p.is_file() and not p.is_symlink())
        require(count<=limits['phase_output_bytes'],'NeRO output ceiling')
        r['owned_output_bytes_at_check']=count
        return elapsed

    def interrupted(signum,frame):
        raise InterruptedError('Gate 29 interrupted by signal '+str(signum))

    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGINT,interrupted)
    progress()
    try:
        require(os.getuid()!=0 and sys.version_info[:2]==(3,8) and
                os.environ.get('TORCH_EXTENSIONS_DIR')==str(out/'torch_extensions') and
                torch.__version__=='1.8.1+cu111' and torch.version.cuda=='11.1' and
                version('open3d')=='0.16.0' and version('PyMCubes')=='0.1.4' and version('nvdiffrast')=='0.3.3' and
                torch.cuda.is_available() and torch.cuda.device_count()==1 and
                torch.cuda.get_device_name(0)==f['resources']['device'],
                'Frozen NeRO GPU environment differs')
        torch.set_num_threads(4)
        torch.set_num_interop_threads(4)
        torch.cuda.set_per_process_memory_fraction(.75)
        r['runtime']=dict(torch=torch.__version__,cuda=torch.version.cuda,open3d=version('open3d'),
                          mcubes=version('PyMCubes'),matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                          cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,device=torch.cuda.get_device_name(0))
        if active=='evaluate':
            from infrastructure.verified_ray_backend import load
            r['backend']=load('predicate_fp64',f['image'])
        else:
            from importlib.util import find_spec
            original=f['upstream_trace_binary']
            g.check(Path(original['binary_path']),original['file'])
            require(find_spec('_raytracing').origin==original['binary_path'],'Original NeRO eager tracer import differs')
            r['backend']=original
        g.shipped_official(f)
        activate_official()
        stage_jit_cache(f,Path('/inputs/jit'),out/'torch_extensions')
        r['jit_cache_files_verified']=len(f['jit_cache'])
        from experiments.bell_nero_gate29_train import bind_human_coordinates
        from network.renderer import NeROShapeRenderer
        r['official_torch_concat_alias']=not hasattr(torch,'concat')
        with official_concat_alias(torch), bind_human_coordinates(NeROShapeRenderer) as original, \
                owned_checkpoint_read(torch,r):
            if active=='train':
                from experiments.bell_nero_gate29_train import run
                run(f,args,out,r,torch,budget,progress,original)
            else:
                from experiments.bell_nero_gate29_evaluate import run
                run(f,args,out,r,torch,budget,progress)
        require(r['checkpoint_loads']==1 and 'checkpoint_window' not in r,'Owned CPU load inventory differs')
        require(sys.gettrace() is None and sys.getprofile() is None,'Unreleased NeRO trace')
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        require(torch.tensor(0.).device.type=='cpu','Leaked CUDA factory state')
        budget()
        r.update(cleanup_verified=True,scientific_modules=imported_sources(g.CODE_MOUNT),
                 peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                 peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
        plugin=out/'torch_extensions/nvdiffrast_plugin/nvdiffrast_plugin.so'
        g.check(plugin,f['jit_cache']['nvdiffrast_plugin/nvdiffrast_plugin.so'])
        r['artifacts']=g.manifest(out,receipt)
        r['status']='complete'
    except BaseException as exc:
        r.update(status='failed',error=dict(type=type(exc).__name__,message=str(exc)))
        raise
    finally:
        torch.set_default_tensor_type('torch.FloatTensor')
        progress()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('preflight','stage','train','evaluate','verify'))
    for name in ('commit','freeze-sha256','authorization-sha256'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--authorization',type=Path)
    args=p.parse_args()
    f=g.plan(args.freeze_sha256)
    if args.phase in ('train','evaluate'):
        native(f,args)
        return
    root=Path(f['output'])
    g.approval(f,args,args.authorization or root/'authorization.json')
    from subprocess import check_output
    require(check_output(['git','rev-parse','HEAD'],cwd=g.ROOT,text=True).strip()==args.commit and
            not check_output(['git','status','--porcelain'],cwd=g.ROOT),'Source is not the clean approved commit')
    if args.phase=='preflight':
        g.preflight(f)
    elif args.phase=='stage':
        g.stage_sources(f,root)
    else:
        from experiments.verify_bell_nero_gate29 import verify
        verify(f,args,root)
    if args.phase in ('preflight','stage'):
        for value in (root,f['image'],f['rgb_root'],f['oracle_root'],f['outside_mask_path'],f['jit_cache_root']):
            print(value)


if __name__=='__main__':
    main()
