"""Exact CLI for one separately authorized conditional V2 native Sphere pilot."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from benchmarks import sphere_native_pilot as p
from experiments import bell_nero_gate29 as native
from infrastructure.signatures import require

g=p.gate
NATIVE=('native','train','evaluate')
if __name__=='__mp_main__':
    native.activate_official()


def native_entry():
    from experiments import sphere_nero as sphere
    from experiments import sphere_native_pilot_train as pilot_train

    binder=sphere.parent.bind_method
    dispatch=SimpleNamespace(**{**vars(g),'approval':p.approval,'context':p.context})
    return binder(native.native,[
        ("    from importlib.metadata import version",
         "    if args.phase!='native':\n"
         "        f=dict(f,arm=args.arm,rgb_files=f['arms'][args.arm]['files'],"
         "calibration_subset_sha256=f['arms'][args.arm]['files']['cameras.json']['sha256'])\n"
         "    from importlib.metadata import version"),
        ('                from experiments.bell_nero_gate29_train import run\n                run(',
         '                pilot_train('),
        ('            else:\n                from experiments.bell_nero_gate29_evaluate import run\n'
         '                run(f,args,out,r,torch,budget,progress)',
         '            elif active==\'evaluate\':\n                extract(f,args,out,r,torch,budget,progress)\n'
         '            else:\n                probe(f,args,out,r,torch,budget,progress)'),
        ("r['checkpoint_loads']==1 and 'checkpoint_window'", "r['checkpoint_loads']==(active!='native') and 'checkpoint_window'"),
    ],g=dispatch,pilot_train=pilot_train.train,extract=extract,probe=probe)


def probe(f,args,out,r,torch,budget,progress):
    from experiments.sphere_native_pilot_probe import run
    run(f,args,out,r,torch,budget,progress)


def extract(f,args,out,report,torch,budget,progress):
    from network import field,renderer
    from experiments import run_sphere_nero_baseline as baseline
    from experiments import sphere_nero as sphere
    from experiments.sphere_native_pilot_train import assets,configure
    from experiments.sphere_native_pilot_score import completed_training
    from scientific_variants.sphere_native_learned_v2 import bind

    parent=SimpleNamespace(STEPS=(p.ENDPOINT,),completed_training=completed_training)
    adapter=SimpleNamespace(configuration=configure,extract=sphere.extract,parent=sphere.parent)
    fn=sphere.parent.bind_method(baseline.extract,[
        ('    from experiments import sphere_nero as adapter\n',''),
        ("receipt['endpoint_relative'] if step==300000", "receipt['endpoint_relative'] if step==f['endpoint']"),
        ("receipt['endpoint_checkpoint'] if step==300000", "receipt['endpoint_checkpoint'] if step==f['endpoint']"),
        ("receipt['endpoint_network_sha256'] if step==300000", "receipt['endpoint_network_sha256'] if step==f['endpoint']"),
    ],b=parent,adapter=adapter)
    with bind(field,renderer,eta=f['arms'][args.arm]['eta'],assets=assets(f,p.NATIVE_ASSETS),
              implementation=f.get('implementation','reference')):
        fn(f,args,out,report,torch,budget,progress)


def settings(f):
    for value in (f['output'],f['image'],f['arms']['I-A']['rgb_root'],f['arms']['T-A']['rgb_root'],
                  f['outside_mask_path'],f['jit_cache_root']):
        print(value)


def stage(f,root):
    from shutil import copyfile
    with patch.object(g,'FREEZE',p.FREEZE):
        g.stage_sources(f,root)
    dst=root/'moments'
    dst.mkdir()
    for key, info in f['assets'].items():
        expected={k:info[k] for k in ('bytes','sha256')}
        path=dst/(key+'.npz')
        copyfile(g.check(Path(info['path']),expected),path)
        g.check(path,expected)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=(*NATIVE,'preflight','stage','admission','pair','verify'))
    ap.add_argument('--arm',choices=p.ARMS)
    for key in ('commit','freeze-sha256','authorization-sha256'):
        ap.add_argument('--'+key,required=True)
    ap.add_argument('--authorization',type=Path)
    args=ap.parse_args()
    f=p.plan(args.freeze_sha256)
    root=Path(f['output'])
    if args.phase in NATIVE:
        require((args.arm in p.ARMS)==(args.phase!='native'),'Invalid native pilot arm')
        native_entry()(f,args)
        return
    p.approval(f,args,args.authorization or root/'authorization.json')
    p.baseline.clean(args.commit)
    if args.phase=='preflight':
        p.preflight(f)
        settings(f)
    elif args.phase=='stage':
        stage(f,root)
        settings(f)
    else:
        from experiments import sphere_native_pilot_score as score
        getattr(score,args.phase)(f,args,root)


if __name__=='__main__':
    main()
