"""Admit Gate 21's saved training and dispatch only its unstarted held phase."""
import argparse
import ast
import inspect
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_regularization_gate21 as original
from experiments import analyze_bell_regularization_gate21 as analysis
from experiments import bell_regularization_gate21 as v1
from experiments import bell_joint_held_gate20 as held

ROOT = original.ROOT
PROTOCOL = 'bell-joint-diffuse-white-gate21-held-v2'
FREEZE = 'docs/protocols/BELL_REGULARIZATION_GATE21_HELD_V2.freeze.json'
ADMISSION = 'docs/results/publication_gate21/training-admission-v1/admission.json'
SOURCE = dict(commit='12d836c395b915e293965cb05eaa8b22cbe37214',
              freeze_sha256='47d619417a3709722c373c43c180f9a42b8787e18b18712cda8c639974febfab',
              authorization_sha256='4777e2013d33e2f5f2341dd83dfd11c04554a5b9dca8e532387c238fc3f1f73c')
FILES = ('experiments/bell_regularization_gate21_completion.py',
         'experiments/run_bell_regularization_gate21_completion.sh',
         'tests/scientific/test_bell_regularization_gate21_completion.py',
         'docs/protocols/BELL_REGULARIZATION_GATE21_HELD_V2.md',original.FREEZE,ADMISSION)
METADATA = ('freeze.json','authorization.json','image-id.txt',f'{original.AMBIENT}.cid',
            f'{original.AMBIENT}-exit-code.txt',f'{original.AMBIENT}-container-absent.txt',
            f'{original.AMBIENT}-console.txt',f'{original.AMBIENT}/recovery.json')


def source_freeze():
    return original.freeze(ROOT/original.FREEZE,SOURCE['freeze_sha256'])


def coefficient_from_source(code):
    """Find the actual diffuse-white computation, leaving receipt metadata untouched."""
    tree = ast.parse(code)
    calls = [n for n in ast.walk(tree) if isinstance(n,ast.Call)
             and isinstance(n.func,ast.Attribute) and n.func.attr=='compute_diffuse_light_regularization']
    original.require(len(calls)==1,'Unexpected diffuse-white computation')
    scope, diffuse = calls[0].args
    original.require(isinstance(scope,ast.Call) and isinstance(diffuse,ast.Subscript)
                     and ast.literal_eval(diffuse.slice)=='diffuse_light','Unexpected diffuse-white input')
    cfg = ast.literal_eval(next(k.value for k in scope.keywords if k.arg=='cfg'))
    return cfg['reg_diffuse_light_lambda']


def verify_white_diagnostic(f, r, history):
    source = v1.trainer_source(original.AMBIENT)
    plan = f['arms'][original.AMBIENT]
    original.require(original.trainer_source_digest(v1.trainer_source)==plan['trainer_sha256'],
                     'Generated trainer differs from the approved training source')
    coefficient = coefficient_from_source(source)
    expected = plan['diffuse_white_diagnostic_coefficient']
    original.require(coefficient==expected and expected==.01
                     and r.get('diffuse_white_diagnostic_coefficient',expected)==expected,
                     'Counterfactual diffuse-white coefficient differs')
    v1.verify_objective(history)
    probes = {}
    for row in history:
        if 'gradient_interactions' in row:
            diag = row['gradient_interactions']['terms']['diffuse_white']
            original.require(diag['weighted_loss']==row['diffuse_white_prior'],
                             'Counterfactual white diagnostic does not match the saved value')
            probes[str(row['completed_updates'])] = diag
    return dict(coefficient=coefficient,recorded_in_native_receipt='diffuse_white_diagnostic_coefficient' in r,
                coefficient_evidence='hash-bound generated training computation',
                optimizer_objective_verified_over_updates=len(history),probes=probes)


def verify_saved_training(f,p,batch):
    args = SimpleNamespace(**SOURCE)
    original.require(batch==Path(f['host_output']) and (batch/'image-id.txt').read_text().strip()==f['image']
                     and original.digest(batch/'freeze.json')==args.freeze_sha256
                     and original.digest(batch/'authorization.json')==args.authorization_sha256
                     and original.read(batch/'authorization.json')==original.authorization(f,args.commit,args.freeze_sha256)
                     and not (batch/'held').exists(),'Wrong original batch or held work already exists')
    v1.native.completed_phase(batch,original.AMBIENT)
    r,h = v1.verify_native(f,args,p,batch,original.AMBIENT)
    archived,_ = original.control_receipts(f,p)
    matched = ('photometric-indices.u32le','sampling-tapes.jsonl','gaussian-tapes.jsonl','initial.json')
    original.require(all(r['outputs'][k]==archived['outputs'][k] for k in matched)
                     and r['learned_light_witnesses'][0]==archived['learned_light_witnesses'][0],
                     'Saved initialization or sampling stream differs from archived control')
    diagnostic = verify_white_diagnostic(f,r,h)
    return r,h,diagnostic


def admission_record():
    f = source_freeze()
    batch = Path(f['host_output'])
    p = original.paths(f)
    r,_,diagnostic = verify_saved_training(f,p,batch)
    exports = ['training.jsonl','step-10000/illumination.npz','step-10000/outer-light-state.npz']
    exports += [f'step-10000/camera-{c}/materials.npz' for c in original.HELD]
    return dict(status='verified_training_independent_held_unstarted',original_execution=SOURCE,original_output=str(batch),
                original_files={name:original.item(batch/name) for name in METADATA},
                endpoint_numeric_files={name:r['outputs'][name] for name in exports},
                original_trainer_sha256=f['arms'][original.AMBIENT]['trainer_sha256'],
                optimizer_returns=r['optimizer_returns'],native_work=r['counters'],elapsed_seconds=r['elapsed_seconds'],
                verified_output_count=len(r['outputs']),original_own_checkpoint_roundtrips=original.STEPS[1:],
                offline_checkpoint_loads=0,diffuse_white=diagnostic)


def definition(out):
    base = source_freeze()
    evidence = original.read(ROOT/ADMISSION)
    original.require(evidence['status']=='verified_training_independent_held_unstarted'
                     and evidence['original_execution']==SOURCE and evidence['original_output']==base['host_output']
                     and evidence['optimizer_returns']==10000
                     and evidence['diffuse_white']['coefficient']==base['arms'][original.AMBIENT]['diffuse_white_diagnostic_coefficient'],
                     'Gate 21 training admission differs')
    return dict(base,protocol=PROTOCOL,host_output=str(out),phases=['held'],archived_training=base['host_output'],
                training_admission=original.item(ROOT/ADMISSION),new_optimizer_updates=0,new_checkpoint_loads=0,
                new_fitting_exposures=0,resources=dict(base['resources'],whole_seconds=11400,batch_output_bytes=1024**3),
                sources=dict(base['sources'],**{name:original.digest(ROOT/name) for name in FILES}))


def freeze(path,sha):
    original.require(path==ROOT/FREEZE and original.digest(path)==sha,'Foreign Gate 21 held freeze')
    f = original.read(path)
    out = Path(f['host_output'])
    original.require(out==out.resolve() and out.parent==Path('/home/isavand/paper/evidence')
                     and out.name.startswith('bell-regularization-gate21-held-v2-') and f==definition(out),
                     'Gate 21 held definition differs')
    return f


def paths(f,native=False):
    return dict(original.paths(f,native),trained=Path('/inputs/trained' if native else f['archived_training']))


def authorization(f,commit,sha):
    return dict(approved=True,protocol=PROTOCOL,commit=commit,freeze_sha256=sha,host_output=f['host_output'],
                image=f['image'],backend=f['backend'],phases=f['phases'],training_admission=f['training_admission'],
                archived_training=f['archived_training'],original_training=SOURCE,resources=f['resources'],
                held_work=f['held_work'],held_roles=f['held_roles'],light_reload_map_directions=f['light_reload_map_directions'],
                optimizer_updates=0,checkpoint_loads=0,fitting_exposures=0,primary_rays=0,
                new_reference_integrations=0,maximum_execution_launches=1,retries=False)


def admitted_training(f,p):
    e = original.read(original.check(ROOT/ADMISSION,f['training_admission']))
    batch = p['trained']
    arm = batch/original.AMBIENT
    for name,identity in e['original_files'].items():
        original.check(batch/name,identity)
    original.require(not (batch/'held').exists(),'Original batch already contains held work')
    r = v1.training_receipt(source_freeze(),SimpleNamespace(**SOURCE),arm,original.AMBIENT)
    original.require(all(r['outputs'][name]==identity for name,identity in e['endpoint_numeric_files'].items()),
                     'Original endpoint numeric identity differs')
    for name,identity in e['endpoint_numeric_files'].items():
        original.check(arm/name,identity)
    return r


def overlay(function,edits=(),**bindings):
    # Retain the frozen integration and numerical assertions, binding only new
    # output provenance and the read-only, separately verified training source.
    scope = dict(function.__globals__,m=sys.modules[__name__],**bindings)
    source = v1.replace(inspect.getsource(function),edits)
    exec(compile(source,f'gate21-held-{function.__name__}','exec'),scope)
    return scope[function.__name__]


def __getattr__(name):
    return getattr(original,name)


execute_held = overlay(held.execute,(
    ("roots={a:Path('/endpoints')/a for a in m.ARMS}",
     "roots={a:p['trained']/a for a in m.ARMS}"),
    ('witness=training_receipt(f,args,root,arm)','witness=admitted_training(f,p)'),
    ("optimizer_returns=0,primary_rays=0,checkpoint_loads=0)",
     "original_training=SOURCE,training_admission=f['training_admission'],\n"
     "           optimizer_returns=0,primary_rays=0,checkpoint_loads=0)"),
),admitted_training=admitted_training,SOURCE=SOURCE,integrator=v1.held_integrator,solve=v1.held_solve)

verify_held = overlay(held.verify,(
    ("    for arm in m.ARMS:",
     "    m.require(r['original_training']==SOURCE and r['training_admission']==f['training_admission'],\n"
     "              'Foreign Gate 21 held endpoint provenance')\n    for arm in m.ARMS:"),
    ("m.check(batch/arm/'recovery.json',r['endpoint_receipts'][arm])",
     "m.check(p['trained']/arm/'recovery.json',r['endpoint_receipts'][arm])"),
),SOURCE=SOURCE,solve=v1.held_solve)


def verified_analysis_input(f,args,p,batch):
    r = admitted_training(f,p)
    arm = p['trained']/original.AMBIENT
    # The phase admission hashed all original files. Recheck those consumed by
    # analysis at this boundary so later mutation cannot change the results.
    for name,identity in r['outputs'].items():
        if name=='training.jsonl' or name.endswith(('materials.npz','-errors.npz','/illumination.npz')):
            original.check(arm/name,identity)
    return r,analysis.baseline.metric.training_history(arm)


analyze = overlay(analysis.analyze,(
    ("    root = batch/m.AMBIENT","    root = p['trained']/m.AMBIENT"),
    ("receipts={rel:m.item(batch/rel) for rel in (f'{m.AMBIENT}/recovery.json','held/receipt.json')},",
     "training_admission=f['training_admission'],original_training=SOURCE,\n"
     "        receipts={f'{m.AMBIENT}/recovery.json':m.item(root/'recovery.json'),"
     "'held/receipt.json':m.item(batch/'held/receipt.json')},"),
),SOURCE=SOURCE)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('preflight','held','verify-held','analyze'))
    for flag in ('commit','freeze-sha256','authorization-sha256'):
        cli.add_argument('--'+flag,required=True)
    cli.add_argument('--authorization',type=Path)
    args = cli.parse_args()
    f = freeze(ROOT/FREEZE,args.freeze_sha256)
    batch = Path(f['host_output'])
    native = args.phase=='held'
    if args.phase!='preflight':
        args.authorization = Path('/authorization.json') if native else batch/'authorization.json'
    original.require(args.authorization is not None and len(args.commit)==40
                     and original.digest(args.authorization)==args.authorization_sha256
                     and original.read(args.authorization)==authorization(f,args.commit,args.freeze_sha256),
                     'Exact separate Gate 21 held approval required')
    p = paths(f,native)
    if args.phase=='preflight':
        original.require(not batch.exists() and batch.parent.is_dir(),'Fresh Gate 21 held output required')
        original.g13.admit(p)
        original.archives(f,p)
        original.control_receipts(f,p)
        admitted_training(f,p)
        print(batch,f['image'],sep='\n')
        for key,path in p.items():
            print(f'{path}\t/inputs/{key}')
    elif native:
        execute_held(f,args,p)
    else:
        original.require(original.digest(batch/'freeze.json')==args.freeze_sha256
                         and (batch/'image-id.txt').read_text().strip()==f['image'],'Foreign Gate 21 held batch')
        v1.native.completed_phase(batch,'held')
        admitted_training(f,p)
        if args.phase=='verify-held':
            verify_held(f,args,p,batch)
        else:
            analyze(f,args,p,batch,verified_analysis_input,verify_held)
        print(f'Gate 21 {args.phase} complete')


if __name__=='__main__':
    signal.signal(signal.SIGTERM,v1.native.interrupted)
    main()
