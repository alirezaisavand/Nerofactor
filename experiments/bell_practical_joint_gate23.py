"""One separately approved reference, isolated admission, history and held batch."""
import argparse
from pathlib import Path
import signal
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_practical_joint_gate23 as m
from experiments import analyze_bell_practical_joint_gate23 as analysis
from experiments import render_bell_practical_joint_gate23 as rendering
from experiments import train_bell_practical_joint_gate23 as training
from experiments.donut_reconstructed_geometry_v1 import interrupted


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight',*m.PHASES,*(f'verify-{x}' for x in m.PHASES),'analyze'))
    for name in ('commit','freeze-sha256','authorization-sha256'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--authorization',type=Path)
    args=parser.parse_args();args.freeze=m.ROOT/m.FREEZE
    f=m.frozen(args.freeze,args.freeze_sha256);batch=Path(f['host_output'])
    native=args.phase in m.PHASES
    args.authorization=Path('/authorization.json') if native else args.authorization or batch/'authorization.json'
    m.require(m.digest(args.authorization)==args.authorization_sha256 and
              m.read(args.authorization)==m.authorization(f,args.commit,args.freeze_sha256),'Exact Gate 23 authorization required')
    p=m.paths(f,native)
    if args.phase=='preflight':
        m.require(not batch.exists(),'Fresh execution path required')
        m.verify_files(p['data'],f['data_files'])
        m.check(p['data']/'admission.json',f['geometry_admission'])
        print(batch);print(f['image'])
        for key,value in p.items():print(f'{key}\t{value}')
    elif args.phase==m.ARM:
        # Only two input roots are available in the fitting worker.
        p=dict(data=Path('/inputs/data'),compatibility=Path('/inputs/compatibility'))
        from unittest.mock import patch
        from benchmarks import bell_reference_e11
        def forbidden_truth(*a,**kw):raise ValueError('Analytic light unavailable during joint fitting')
        with patch.object(bell_reference_e11,'environment',forbidden_truth):
            training.execute(f,args,p)
    elif native:
        if args.phase=='reference':
            p={k:p[k] for k in ('data','oracle','third')}
        elif args.phase=='compatibility':
            p=dict(data=Path('/inputs/data'),reference=Path('/inputs/reference'))
        elif args.phase=='held':
            p={k:p[k] for k in ('data','oracle','audit')}
            p.update(endpoint=Path('/inputs/endpoint'))
        rendering.execute(f,args,p,args.phase)
    elif args.phase.startswith('verify-'):
        analysis.verify_phase(f,args,p,batch,args.phase[7:])
    else:
        analysis.analyze(f,args,p,batch)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    main()
