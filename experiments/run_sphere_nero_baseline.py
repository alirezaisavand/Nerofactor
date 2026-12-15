"""Authorized native phases and file-only verification for Sphere scalar NeRO."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import sphere_nero_baseline as b
from benchmarks import bell_nero_gate29 as gate
from experiments import bell_nero_gate29 as native
from infrastructure.signatures import require

if __name__=='__mp_main__':
    native.activate_official()


@contextmanager
def owned_reads(torch, report, phase):
    original=torch.load
    cap=1 if phase=='train' else len(b.STEPS)

    def load(stream,*args,**kwargs):
        window=report.get('checkpoint_window')
        require(window is not None and report['checkpoint_loads']<cap and not args
                and kwargs=={'map_location':'cpu'} and callable(getattr(stream,'fileno',None))
                and os.path.samestat(os.fstat(stream.fileno()),Path(window).stat()),
                'Unauthorized Sphere checkpoint deserialization')
        report['checkpoint_loads']+=1
        return original(stream,**kwargs)

    with patch.object(torch,'load',load):
        yield


def extract(f,args,out,report,torch,budget,progress):
    import yaml
    import nvdiffrast.torch.ops as ops
    import numpy as np
    from network import field,renderer
    from experiments import sphere_nero as adapter
    from experiments import bell_nero_gate29_evaluate as ev
    from infrastructure.g_checkpoint import strict_network_load

    gate.check(Path(ops._get_plugin().__file__),f['jit_cache']['nvdiffrast_plugin/nvdiffrast_plugin.so'])
    train=Path('/inputs/training-result')
    receipt=b.completed_training(f,args,train)
    report.update(training_receipt=gate.item(train/'training.json'),steps=[])
    outside=np.load(gate.check(Path('/inputs/mask.npy'),f['outside_mask']),allow_pickle=False,mmap_mode='r')
    workspace=out/'workspace'
    workspace.mkdir()
    (workspace/'assets').symlink_to(gate.CODE_MOUNT/'assets',target_is_directory=True)
    os.chdir(workspace)
    cfg=adapter.configuration(yaml.safe_load((gate.CODE_MOUNT/gate.CONFIG).read_text()),args.arm,f['seed'])
    with patch.object(torch.optim.Adam,'step',side_effect=AssertionError('Optimizer in extraction')),torch.no_grad():
        for step in b.STEPS:
            key=str(step)
            name=receipt['endpoint_relative'] if step==300000 else f'model-step{step}.pth'
            expected=receipt['endpoint_checkpoint'] if step==300000 else receipt['kept'][key]
            signature=receipt['endpoint_network_sha256'] if step==300000 else receipt['retained_network_sha256'][key]
            path=gate.check(train/name,expected)
            model=renderer.NeROShapeRenderer(cfg,training=False)
            report['checkpoint_window']=str(path)
            try:
                identity,data=adapter.parent.own_checkpoint(path,step,model,torch,expected=expected)
            finally:
                del report['checkpoint_window']
            loaded=strict_network_load(model,data['network_state_dict'],torch)
            del data
            model.eval().cuda()
            require(adapter.parent.state_sha(model.state_dict())==signature,'Checkpoint network identity differs')
            row=dict(step=step,checkpoint=identity,network_sha256=signature,strict_load=loaded,
                     grid_tiles=0,MC_attempts=0,MC_returns=0)
            report['steps'].append(row)
            folder=out/key
            folder.mkdir()
            adapter.extract(model,field,folder,outside,torch,row,budget,progress)
            row['negative_extension']=ev.inherited.p.negative_extension(
                np.load(folder/'raw-SDF-grid.npy',allow_pickle=False,mmap_mode='r'),outside)
            require(row['grid_tiles']==512 and row['MC_attempts']==row['MC_returns']==1
                    and adapter.parent.state_sha(model.state_dict())==signature,'Endpoint capture drift')
            budget()
            progress()
            del model
            torch.cuda.empty_cache()


def native_entry():
    from experiments.sphere_nero import trainer, parent
    dispatch=SimpleNamespace(**{**vars(gate),'approval':b.approval,'context':b.context})
    return parent.bind_method(native.native, [
        ("    from importlib.metadata import version",
         "    f=dict(f,arm=args.arm,rgb_files=f['arms'][args.arm]['files'],"
         "calibration_subset_sha256=f['arms'][args.arm]['files']['cameras.json']['sha256'])\n"
         "    from importlib.metadata import version"),
        ("owned_checkpoint_read(torch,r):","owned_reads(torch,r,active):"),
        ('                from experiments.bell_nero_gate29_train import run\n                run(',
         '                train()('),
        ('                from experiments.bell_nero_gate29_evaluate import run\n                run(',
         '                extract('),
        ("r['checkpoint_loads']==1", "r['checkpoint_loads']==(1 if active=='train' else 3)")
    ],g=dispatch,owned_reads=owned_reads,train=trainer,extract=extract)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','stage','train','evaluate','pair','verify'))
    parser.add_argument('--arm',choices=b.ARMS)
    for key in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+key,required=True)
    parser.add_argument('--authorization',type=Path)
    args=parser.parse_args()
    f=b.plan(args.freeze_sha256)
    if args.phase in ('train','evaluate'):
        require(args.arm in b.ARMS,'Missing native arm')
        native_entry()(f,args)
        return
    root=Path(f['output'])
    b.approval(f,args,args.authorization or root/'authorization.json')
    b.clean(args.commit)
    if args.phase=='preflight':
        b.preflight(f)
        print_settings(f)
    elif args.phase=='stage':
        stage(f,root)
        print_settings(f)
    else:
        from experiments.score_sphere_nero import compare_pair, verify
        (compare_pair if args.phase=='pair' else verify)(f,args,root)


def print_settings(f):
    """Write the six-line settings record consumed by the host launcher."""
    for value in (f['output'], f['image'], f['arms']['N-I']['rgb_root'],
                  f['arms']['N-A']['rgb_root'], f['outside_mask_path'], f['jit_cache_root']):
        print(value)


def stage(f,root):
    # Gate 29's staging copies the active freeze into the restricted worker tree.
    with patch.object(gate,'FREEZE',b.FREEZE):
        gate.stage_sources(f,root)


if __name__=='__main__':
    main()
