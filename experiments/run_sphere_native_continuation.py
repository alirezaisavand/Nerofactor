"""Authorized host and staged native entry points for the Sphere continuation."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import sphere_native_continuation as p
from experiments import bell_nero_gate29 as native
from experiments import run_sphere_native_pilot as pilot_cli
from infrastructure.signatures import require

g=p.g
NATIVE=('replay-a','replay-b','train','evaluate')
if __name__=='__mp_main__':
    native.activate_official()


@contextmanager
def owned_reads(torch,report,phase):
    load=torch.load
    cap=2 if phase=='evaluate' else 1
    def guard(stream,*args,**kwargs):
        path=report.get('checkpoint_window')
        require(path and not args and kwargs=={'map_location':'cpu'} and
                report['checkpoint_loads']<cap and callable(getattr(stream,'fileno',None)) and
                os.path.samestat(os.fstat(stream.fileno()),Path(path).stat()),
                'Unauthorized continuation checkpoint read')
        report['checkpoint_loads']+=1
        return load(stream,**kwargs)
    with patch.object(torch,'load',guard):
        yield


def native_entry():
    from experiments.sphere_nero import parent
    from experiments import sphere_native_continuation_train as train

    dispatch=SimpleNamespace(**{**vars(g),'approval':p.approval,'context':p.pilot.context})
    return parent.bind_method(native.native,[
        ('    from importlib.metadata import version',
         "    f=dict(f,arm=args.arm,rgb_files=f['arms'][args.arm]['files'],"
         "calibration_subset_sha256=f['arms'][args.arm]['files']['cameras.json']['sha256'])\n"
         '    from importlib.metadata import version'),
        ("limits[active+'_inner_seconds']","limits[('replay' if active.startswith('replay-') else active)+'_inner_seconds']"),
        ('owned_checkpoint_read(torch,r):','owned_reads(torch,r,active):'),
        ("            if active=='train':\n                from experiments.bell_nero_gate29_train import run\n"
         '                run(f,args,out,r,torch,budget,progress,original)',
         "            if active!='evaluate':\n                train(f,args,out,r,torch,budget,progress,original)"),
        ('                from experiments.bell_nero_gate29_evaluate import run\n'
         '                run(f,args,out,r,torch,budget,progress)',
         '                extract(f,args,out,r,torch,budget,progress)'),
        ("r['checkpoint_loads']==1","r['checkpoint_loads']==(2 if active=='evaluate' else 1)"),
    ],g=dispatch,owned_reads=owned_reads,train=train.run,extract=extract)


def extract(f,args,out,report,torch,budget,progress):
    from network import field,renderer
    from experiments import run_sphere_nero_baseline as legacy
    from experiments import sphere_nero as sphere
    from experiments import sphere_native_continuation_score as score
    from experiments.sphere_native_continuation_tensor import export
    from experiments.sphere_native_pilot_train import assets,configure
    from scientific_variants.sphere_native_learned_v2 import bind

    parent=SimpleNamespace(STEPS=p.STEPS,completed_training=score.completed)
    adapter=SimpleNamespace(configuration=configure,extract=sphere.extract,parent=sphere.parent)
    run=sphere.parent.bind_method(legacy.extract,[
        ('    from experiments import sphere_nero as adapter\n',''),
        ('            row[\'negative_extension\']',
         "            export(model,folder,f,args,torch,row)\n            row['negative_extension']"),
    ],b=parent,adapter=adapter,export=export)
    with bind(field,renderer,eta=f['arms'][args.arm]['eta'],assets=assets(f,p.pilot.NATIVE_ASSETS),
              implementation=f['implementation']):
        run(f,args,out,report,torch,budget,progress)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=(*NATIVE,'preflight','stage','admission','pair','verify'))
    ap.add_argument('--arm',choices=p.ARMS)
    for k in ('commit','freeze-sha256','authorization-sha256'):
        ap.add_argument('--'+k,required=True)
    ap.add_argument('--authorization',type=Path)
    args=ap.parse_args()
    f=p.plan(args.freeze_sha256)
    root=Path(f['output'])
    if args.phase in NATIVE:
        require(args.arm in p.ARMS,'Missing arm')
        native_entry()(f,args)
        return
    p.approval(f,args,args.authorization or root/'authorization.json')
    p.pilot.baseline.clean(args.commit)
    if args.phase=='preflight':
        p.preflight(f)
        pilot_cli.settings(f)
    elif args.phase=='stage':
        with patch.object(p.pilot,'FREEZE',p.FREEZE):
            pilot_cli.stage(f,root)
        pilot_cli.settings(f)
    else:
        from experiments import sphere_native_continuation_score as score
        getattr(score,args.phase)(f,args,root)


if __name__=='__main__':
    main()
