"""One frozen Cat reference, three training histories and independent held replay."""
import argparse
from pathlib import Path
import signal
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import cat_confirmation_gate18 as m
from experiments import analyze_cat_confirmation_gate18 as analysis
from experiments.bell_illumination_reference_gate15 import validate_runtime
from experiments.cat_confirmation_render_gate18 import rendering


def endpoint_roots(f,args):
    endpoints={}
    for arm in m.ARMS:
        root=Path('/endpoints')/arm
        receipt=m.read(root/'recovery.json')
        m.require(receipt['protocol']==m.PROTOCOL and receipt['arm']==arm and receipt['commit']==args.commit
                  and receipt['freeze_sha256']==args.freeze_sha256 and receipt['authorization_sha256']==args.authorization_sha256
                  and receipt['reference_verification_sha256']==args.reference_verification_sha256
                  and receipt['optimizer_returns']==10000 and receipt['status']=='complete'
                  and receipt['cleanup_verified'] and receipt['scientific_work_complete'] and receipt['backend']==f['backend'],
                  'Foreign Cat fixed endpoint')
        endpoints[arm]=(root,receipt['outputs'])
    return endpoints


def completed_phase(batch,phase):
    m.require((batch/f'{phase}-exit-code.txt').read_text().strip()=='0'
              and (batch/f'{phase}-container-absent.txt').read_text().strip()=='absent','Incomplete Cat native phase: '+phase)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('preflight',*m.PHASES,*(f'verify-{x}' for x in m.PHASES),'analyze'))
    for flag in ('commit','freeze-sha256','authorization-sha256'):
        cli.add_argument('--'+flag,required=True)
    cli.add_argument('--reference-verification-sha256')
    cli.add_argument('--authorization',type=Path)
    args=cli.parse_args()
    args.freeze=m.ROOT/m.FREEZE
    f=m.freeze(args.freeze,args.freeze_sha256)
    batch=Path(f['host_output'])
    native=args.phase in m.PHASES
    if args.phase!='preflight':
        args.authorization=Path('/authorization.json') if native else batch/'authorization.json'
    m.require(args.authorization is not None and len(args.commit)==40 and m.digest(args.authorization)==args.authorization_sha256
              and m.read(args.authorization)==m.authorization(f,args.commit,args.freeze_sha256),
              'Exact separate Cat batch approval required')
    p=m.paths(f,native)
    if args.phase=='preflight':
        m.require(not batch.exists() and batch.parent.is_dir(),'Fresh Cat output required')
        m.ensure_inputs(f,p)
        m.geometry(f,p['mesh'])
        print(batch,f['image'],sep='\n')
        for key,path in p.items():
            print(str(path)+'\t/inputs/'+key)
        return
    if native:
        validate_runtime((args.authorization,*p.values()))
        m.ensure_inputs(f,p)
        if args.phase=='reference':
            rendering(f,args,p,Path('/outputs/reference'),'reference')
        elif args.phase=='held':
            ref,verification=Path('/reference'),Path('/reference-verification.json')
            endpoints=endpoint_roots(f,args)
            validate_runtime((ref,verification,*(root for root,_ in endpoints.values())))
            analysis.admitted_reference(f,args,ref,verification)
            rendering(f,args,p,Path('/outputs/held'),'held',ref,endpoints)
        else:
            from experiments.train_cat_confirmation_gate18 import train
            train(f,args,p)
        return
    m.require(m.digest(batch/'freeze.json')==args.freeze_sha256
              and (batch/'image-id.txt').read_text().strip()==f['image'],'Foreign Cat output')
    if args.phase=='verify-reference':
        completed_phase(batch,'reference')
        analysis.reference_admission(f,args,p,batch)
    elif args.phase=='analyze':
        for phase in m.PHASES:
            completed_phase(batch,phase)
        analysis.analyze(f,args,p,batch)
    else:
        phase=args.phase[7:]
        completed_phase(batch,phase)
        verified=analysis.admitted_reference(f,args,batch/'reference',batch/'reference-verification.json')
        if phase=='held':
            analysis.verify_render(f,args,p,batch,False)
        else:
            analysis.verify_training(f,args,p,batch,phase,verified)
    print(f'Cat Gate 18 {args.phase} completed')


if __name__=='__main__':
    from experiments.donut_reconstructed_geometry_v1 import interrupted
    signal.signal(signal.SIGTERM,interrupted)
    main()
