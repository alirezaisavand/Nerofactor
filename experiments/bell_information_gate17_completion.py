"""File-only verification fix and entry point for the unstarted held phase."""
import argparse
import inspect
from pathlib import Path
import signal
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_information_gate17_completion as m
from experiments import analyze_bell_information_gate17 as analysis
from experiments import bell_information_gate17 as original
from experiments import bell_tensor_gate16_v2 as g16
from experiments import bell_tensor_held_gate16 as held


def corrected_file_verifier():
    # Keep the failed launcher and frozen v1 verifier exactly as executed.
    source=inspect.getsource(analysis.verify_training)
    wrong='physical-tensor-admission.npz'
    m.require(source.count(wrong)==2,'Unexpected Gate 17 verifier sites')
    namespace=dict(analysis.verify_training.__globals__)
    exec(compile(source.replace(wrong,'tensor-physical-admission.npz'),'gate17-corrected-file-verifier','exec'),namespace)
    return namespace['verify_training']


def verify_saved_training(f,args,p,batch):
    m.admitted_training(f,p)
    return corrected_file_verifier()(m.source_freeze(),m.source_args(),p,p['trained'])


def overlay(function,edits,**bindings):
    source=g16.replace(inspect.getsource(function),edits)
    namespace=dict(function.__globals__,m=m,**bindings)
    exec(compile(source,'gate17-held-continuation','exec'),namespace)
    return namespace[function.__name__]


def held_execution():
    return overlay(held.execute,(
        ("roots={arm:Path('/endpoints')/arm for arm in m.ARMS}","roots={arm:p['trained']/arm for arm in m.ARMS}"),
        ('''        r=m.read(root/'recovery.json')
        m.require(r['commit']==args.commit and r['freeze_sha256']==args.freeze_sha256
                  and r['authorization_sha256']==args.authorization_sha256 and r['protocol']==m.PROTOCOL
                  and r['arm']==arm and r['optimizer_returns']==10000 and r['status']=='complete'
                  and r['scientific_work_complete'] and r['cleanup_verified'],'Foreign held tensor endpoint')''',
         '        r=m.admitted_training(f,p)'),
    ),solve=original.solve,validate_capture=original.validate_capture)


def analysis_entry():
    return overlay(analysis.analyze,(
        ("metrics.material_metrics(batch/m.ARM,step,c,d,endpoint)",
         "metrics.material_metrics(p['trained']/m.ARM,step,c,d,endpoint)"),
        ("    base=m.read(batch/'authorization.json')\n",''),
        ("archived_control=base['Gate16_control']","archived_control=f['control_results'],training_admission=f['training_admission']"),
        ("m.item(batch/m.ARM/'recovery.json')","m.item(p['trained']/m.ARM/'recovery.json')"),
    ),verify_training=verify_saved_training)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('preflight','held','verify-held','analyze'))
    for flag in ('commit','freeze-sha256','authorization-sha256'):
        cli.add_argument('--'+flag,required=True)
    cli.add_argument('--authorization',type=Path)
    args=cli.parse_args()
    f=m.freeze(m.ROOT/m.FREEZE,args.freeze_sha256)
    batch=Path(f['host_output'])
    native=args.phase=='held'
    if args.phase!='preflight':
        args.authorization=Path('/authorization.json') if native else batch/'authorization.json'
    m.require(args.authorization is not None and len(args.commit)==40
              and m.digest(args.authorization)==args.authorization_sha256
              and m.read(args.authorization)==m.authorization(f,args.commit,args.freeze_sha256),
              'Exact separate Gate 17 held approval required')
    p=m.paths(f,native)
    if args.phase=='preflight':
        m.require(not batch.exists() and batch.parent.is_dir(),'Fresh Gate 17 held output required')
        m.require(not (p['trained']/'held').exists(),'Original batch already contains held work')
        m.archives(f,p)
        m.g15.parent.admit(p)
        verify_saved_training(f,args,p,batch)
        print(batch,f['image'],sep='\n')
        for key,path in p.items():
            print(str(path)+'\t/inputs/'+key)
        return
    if native:
        held_execution()(f,args,p)
        return
    m.require(m.digest(batch/'freeze.json')==args.freeze_sha256
              and (batch/'image-id.txt').read_text().strip()==f['image']
              and (batch/'held-exit-code.txt').read_text().strip()=='0'
              and (batch/'held-container-absent.txt').read_text().strip()=='absent',
              'Foreign or incomplete Gate 17 held batch')
    # No changes to angular work, visibility replay, or component limits.
    from types import FunctionType
    verify=FunctionType(held.verify.__code__,dict(held.verify.__globals__,m=m,solve=original.solve))
    verify(f,args,p,batch)
    if args.phase=='analyze':
        analysis_entry()(f,args,p,batch)
    print(f'Gate 17 held continuation {args.phase} completed')


if __name__=='__main__':
    from experiments.donut_reconstructed_geometry_v1 import interrupted
    signal.signal(signal.SIGTERM,interrupted)
    main()
