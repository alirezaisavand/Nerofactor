"""Continue Gate 15 from its verified references and separately admitted L1 exports."""
import argparse
from hashlib import sha256
import inspect
from pathlib import Path
import signal
import sys
from types import FunctionType, SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_illumination_gate15_v2 as m
from experiments import analyze_bell_illumination_gate15 as analysis
from experiments import bell_illumination_reference_gate15 as reference
from experiments import train_bell_illumination_gate15 as training
from experiments.donut_reconstructed_geometry_v1 import interrupted
from experiments.prepare_bell_gate13_relighting import endpoint_material


class Acquisition(training.Acquisition):
    # The inherited generated trainer calls this exact path/digest signature at exit.
    freeze = staticmethod(m.freeze)

    def runtime(self,args):
        f,p = self.f,self.p
        m.require(args.phase=='L01' and args.output==Path('/outputs/L01') and not args.output.exists()
                  and args.initial_sha256==f['base_initial']['sha256']
                  and m.digest(args.initial)==args.initial_sha256,'Fresh L01 initialization required')
        reference.validate_runtime((args.authorization,*p.values()))
        m.verified_control(f,p)
        a,_ = m.admitted_inputs(f,p)
        old = a['original']
        archived = SimpleNamespace(**{k:old[k] for k in ('commit','freeze_sha256','authorization_sha256')})
        self.reference = reference.verified_phase(f,archived,'references',p['prior']/'references')
        return dict(f,arm_training=dict(f['arms']['L01'],initial_sha256=args.initial_sha256,
                    benchmark_generation_sha256=m.parent.GENERATION)),m.read(args.authorization)


def train(f,args,p):
    args.output = Path('/outputs/L01')
    args.image_id = f['image']
    args.initial = args.arm_initial = p['initial']
    args.oracle = args.benchmark = p['oracle']
    args.admission,args.verification = p['admission'],p['verification']
    args.initial_sha256,args.benchmark_sha256 = f['base_initial']['sha256'],m.parent.GENERATION
    code = training.trainer_source()
    m.require(sha256(code.encode()).hexdigest()==f['arms']['L01']['trainer_sha256'],
              'Original Gate 15 trainer overlay differs')
    namespace = dict(__name__='bell_gate15_v2_native',__file__=str(m.ROOT/'experiments/donut_material_recovery_v1.py'))
    exec(compile(code,'bell-illumination-gate15-v2','exec'),namespace)
    namespace.update(SHADER=m.parent.SHADER,POLICY=m.parent.POLICY)
    namespace['train'](args,acquisition=Acquisition(f,p,args))


def endpoint_paths(f,args,paths,camera,view):
    a,_ = m.admitted_inputs(f,paths)
    saved = a['held_exports'][str(camera)]
    m.require(saved['count']==len(view['pixel_indices']),'Admitted L1 held support differs')
    l1 = m.check(paths['prior']/saved['path'],saved['identity'])
    l01_root = Path('/endpoints/L01')
    r = m.read(l01_root/'recovery.json')
    m.require(r['commit']==args.commit and r['freeze_sha256']==args.freeze_sha256
              and r['authorization_sha256']==args.authorization_sha256
              and r['protocol']==m.PROTOCOL and r['arm']=='L01' and r['optimizer_returns']==10000
              and r['status']=='complete' and r['scientific_work_complete'] and r['cleanup_verified'],
              'Exact native L01 endpoint receipt required')
    name = f'step-10000/camera-{camera}/materials.npz'
    l01 = m.check(l01_root/name,r['outputs'][name])
    return dict(L1=l1,L01=l01)


def overlay(function,replacements,**bindings):
    """Apply a small exact-site acquisition overlay in a private namespace."""
    code = inspect.getsource(function)
    for old,new in replacements:
        m.require(code.count(old)==1,f'Expected one continuation binding in {function.__name__}: {old}')
        code = code.replace(old,new,1)
    ns = dict(function.__globals__,m=m,**bindings)
    exec(compile(code,f'gate15-v2-{function.__name__}','exec'),ns)
    return ns[function.__name__]


def render():
    start = '                        from experiments.prepare_bell_gate13_relighting import endpoint_material\n'
    end = '                    def fetch(ids,grid,kind):'
    code = inspect.getsource(reference.execute)
    m.require(code.count(start)==code.count(end)==1 and code.index(start)<code.index(end),
              'Original held endpoint-loading block changed')
    old = code[code.index(start):code.index(end)]
    new = ('                        materials = {arm:endpoint_material(path,view)[0] for arm,path in\n'
           '                                     endpoint_paths(f,args,paths,camera,view).items()}\n\n')
    return overlay(reference.execute,(
        ("    validate_runtime((Path('/authorization.json'),*paths.values(),*(Path('/endpoints')/arm for arm in m.ARMS\n"
         "                                                                if args.phase=='held')))",
         "    validate_runtime((Path('/authorization.json'),*paths.values(),Path('/endpoints/L01')))"),
        (old,new),
        ("             cameras={},outputs=artifacts,cleanup_verified=False)",
         "             cameras={},outputs=artifacts,cleanup_verified=False,L1_offline_admission=f['offline_admission'])"),
    ),endpoint_paths=endpoint_paths,endpoint_material=endpoint_material)


def verify_l01():
    return overlay(analysis.verify_training,(
        ("v = numeric(batch/'references/camera-58.npz')","v = numeric(p['prior']/'references/camera-58.npz')"),
    ))


def archived_analysis_identity(f,p):
    # The analysis reader only needs independent path identities and original elapsed time.
    # The failed native receipt remains a separate immutable input.
    a, files = m.admitted_inputs(f,p)
    return dict(outputs={k[3:]:identity for k,identity in files.items() if k.startswith('L1/')},
                elapsed_seconds=m.read(p['prior']/'L1/recovery.json')['elapsed_seconds'],
                offline_admission=f['offline_admission'],original=a['original'])


def compare():
    return overlay(analysis.analyze,(
        ("roots = dict(L0=p['L0'],**{arm:batch/arm for arm in m.ARMS})",
         "roots = dict(L0=p['L0'],L1=p['prior']/'L1',L01=batch/'L01')\n    refs = p['prior']/'references'"),
        ("controls = dict(L0=control,**{a:m.read(roots[a]/'recovery.json') for a in m.ARMS})",
         "controls = dict(L0=control,L1=archived_analysis_identity(f,p),L01=m.read(roots['L01']/'recovery.json'))"),
        ("reference_view(batch/'references',d,camera)", "reference_view(refs,d,camera)"),
        ("reference_observations_to_generate=f['reference_observations_to_generate'],",
         "archived_reference_observations=f['archived_reference_observations'],new_reference_observations=0,"),
        ("sensitivity_associations(batch/'references',data,roots,controls)", "sensitivity_associations(refs,data,roots,controls)"),
        ("acquisition_timing={s:m.read(batch/s/'receipt.json')['elapsed_seconds'] for s in ('references','held')},",
         "acquisition_timing={'archived_references':m.read(refs/'receipt.json')['elapsed_seconds'],\n"
         "                            'held':m.read(batch/'held/receipt.json')['elapsed_seconds']},\n"
         "        L1_original_native_status='failed',L1_offline_admission=f['offline_admission'],"),
        ("authorization_sha256=args.authorization_sha256,native={s:m.item(batch/s/'receipt.json')\n"
         "            for s in ('references','held')},controls={arm:m.item(root/'recovery.json') for arm,root in roots.items()},",
         "authorization_sha256=args.authorization_sha256,held_receipt=m.item(batch/'held/receipt.json'),\n"
         "        archived_reference_receipt=m.item(refs/'receipt.json'),L1_offline_admission=f['offline_admission'],\n"
         "        original_L1_failed_receipt=m.item(roots['L1']/'recovery.json'),\n"
         "        native_controls={arm:m.item(roots[arm]/'recovery.json') for arm in ('L0','L01')},"),
    ),archived_analysis_identity=archived_analysis_identity)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('preflight','L01','held','verify-L01','verify-held','analyze'))
    for flag in ('commit','freeze-sha256','authorization-sha256'):
        cli.add_argument('--'+flag,required=True)
    cli.add_argument('--authorization',type=Path)
    args = cli.parse_args()
    preflight = args.phase=='preflight'
    native = args.phase in m.PHASES
    args.freeze = m.ROOT/m.FREEZE
    f = m.freeze(args.freeze,args.freeze_sha256,verify_archives=preflight)
    batch = Path(f['host_output'])
    auth_path = args.authorization if preflight else (Path('/authorization.json') if native else batch/'authorization.json')
    m.require(auth_path is not None and len(args.commit)==40 and
              m.read(auth_path)==m.authorization(f,args.commit,args.freeze_sha256)
              and m.digest(auth_path)==args.authorization_sha256,'Exact separate continuation approval required')
    args.authorization = auth_path
    p = m.paths(f,native=native)
    if preflight:
        m.require(not batch.exists() and batch.parent.is_dir(),'Fresh continuation batch required')
        m.parent.admit(p)
        m.verified_control(f,p)
        print(batch,f['image'],sep='\n')
        for key,path in p.items():
            print(str(path)+'\t/inputs/'+key)
    elif native:
        if args.phase=='L01':
            train(f,args,p)
        else:
            render()(f,args,p,Path('/outputs/held'))
    else:
        m.require(m.digest(batch/'freeze.json')==args.freeze_sha256
                  and (batch/'image-id.txt').read_text().strip()==f['image'],'Exact continuation evidence required')
        if args.phase=='verify-L01':
            verify_l01()(batch,f,args,'L01',m.verified_control(f,p),p)
        elif args.phase=='verify-held':
            verify = FunctionType(analysis.verify_captures.__code__,dict(analysis.verify_captures.__globals__,m=m))
            r = verify(batch,f,args,p,'held')
            m.require(r['L1_offline_admission']==f['offline_admission'],'Held L1 admission identity differs')
        else:
            m.admitted_inputs(f,p,verify_files=True)
            compare()(batch,f,args,p)
        print(f'Gate 15 v2 {args.phase} completed')


if __name__=='__main__':
    signal.signal(signal.SIGTERM,interrupted)
    main()
