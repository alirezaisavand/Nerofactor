"""One exactly authorized paired Sphere material/illumination lifecycle."""
import argparse
from pathlib import Path
from types import FunctionType, SimpleNamespace
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import sphere_stage2_joint_plan as plan
from experiments import sphere_stage2_compatibility as compatibility
from experiments import train_sphere_stage2_transfer as training
from experiments import sphere_stage2_held as held
from experiments import render_bell_practical_joint_gate23 as render
from benchmarks import bell_practical_joint_gate23 as gate23
from infrastructure.signatures import require

g=plan.g


def preflight(f):
    require(not Path(f['output']).exists() and f==plan.proposal(),'Foreign Stage-II plan or consumed output')
    for arm in plan.ARMS:
        r=plan.receiver_plan(f,arm)
        gate23.verify_files(Path(r['data_root']),r['data_files'])
        gate23.verify_files(Path(r['held_root']),r['held_files'])
        g.check(Path(r['HDR_path']),r['HDR_identity'])
        g.check(Path(r['oracle_path']),r['oracle_identity'])
    print(f['output'])
    print(f['image'])
    for a in plan.ARMS:
        print(f['receivers'][a]['data_root'])
        print(f['receivers'][a]['held_root'])
    r=f['receivers']['N-A']
    print(r['HDR_path'])
    print(r['oracle_path'])


def held_dispatch(f,args,p):
    m=SimpleNamespace(**{**vars(gate23),'identity':compatibility.identity})
    execute=FunctionType(render.execute.__code__,dict(render.execute.__globals__,m=m,held=held.held))
    return execute(f,args,p,'held')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','reference','compatibility','Final-Ambient-Joint','held',
                      'verify-reference','verify-compatibility','verify-Final-Ambient-Joint','verify-held','analyze'))
    parser.add_argument('--receiving-arm',choices=plan.ARMS)
    for key in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+key,required=True)
    parser.add_argument('--authorization',type=Path)
    args=parser.parse_args()
    args.freeze=plan.ROOT/plan.FREEZE
    f=plan.frozen(args.freeze,args.freeze_sha256)
    root=Path(f['output'])
    native=args.phase in ('reference','compatibility','Final-Ambient-Joint','held')
    args.authorization=Path('/authorization.json') if native else args.authorization or root/'authorization.json'
    require(g.digest(args.authorization)==args.authorization_sha256
            and g.read(args.authorization)==plan.authorization(f,args.commit,args.freeze_sha256),'Exact Sphere Stage-II approval required')
    if args.phase=='preflight':
        preflight(f)
        return
    if args.phase=='analyze':
        from experiments import analyze_sphere_stage2_joint as analysis
        analysis.analyze(f,args,root)
        return
    require(args.receiving_arm in plan.ARMS,'Missing receiving arm')
    r=plan.receiver_plan(f,args.receiving_arm)
    phase=args.phase
    if phase=='Final-Ambient-Joint':
        from benchmarks import bell_reference_e11
        def forbidden(*a,**k):
            raise ValueError('Analytic lighting unavailable in the Sphere training worker')
        with patch.object(bell_reference_e11,'environment',forbidden):
            training.execute(r,args,dict(data=Path('/inputs/data'),compatibility=Path('/inputs/compatibility')),plan.frozen)
    elif phase in ('reference','compatibility'):
        p=dict(data=Path('/inputs/data'))
        if phase=='compatibility':
            p['reference']=Path('/inputs/reference')
        compatibility.dispatch(r,args,p,phase)
    elif phase=='held':
        p={k:Path('/inputs')/k for k in ('data','held','endpoint','hdr','oracle')}
        if not r['oracle_reference_generation']:
            p['oracle_control']=Path('/inputs/oracle_control')
        held_dispatch(r,args,p)
    elif phase in ('verify-reference','verify-compatibility'):
        compatibility.verify(r,args,root/args.receiving_arm,phase[7:])
    elif phase=='verify-Final-Ambient-Joint':
        from experiments import analyze_sphere_stage2_joint as analysis
        analysis.verify_training(r,args,root/args.receiving_arm)
    elif phase=='verify-held':
        from experiments import analyze_sphere_stage2_joint as analysis
        analysis.verify_held(r,args,root/args.receiving_arm)


if __name__=='__main__':
    main()
