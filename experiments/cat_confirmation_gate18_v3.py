"""File-only reprojection repair and continuation from the saved Cat reference."""
import argparse
import inspect
from pathlib import Path
import signal
import sys
from types import FunctionType,SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import cat_confirmation_gate18_v3 as m
from experiments import cat_confirmation_gate18_v2 as old
from experiments import analyze_cat_confirmation_gate18 as offline
from experiments import cat_confirmation_gate18 as entry
from experiments import cat_confirmation_render_gate18 as native
from experiments import train_cat_confirmation_gate18 as training
from experiments.bell_illumination_reference_gate15 import validate_runtime
from experiments.bell_tensor_gate16_v2 import replace


def bind(function,**bindings):
    scope=dict(function.__globals__,m=m)
    scope.update(bindings)
    return FunctionType(function.__code__,scope)


def overlay(function,edits,**bindings):
    from textwrap import dedent
    source=replace(dedent(inspect.getsource(function)),edits)
    scope=dict(function.__globals__,m=m)
    scope.update(bindings)
    exec(compile(source,'cat-gate18-v3-'+function.__name__,'exec'),scope)
    return scope[function.__name__]


def compare_geometry(geo,saved,ray,pose,k):
    """Check FP32 reprojection summaries and an independent FP64 projection."""
    hit=ray['hit']
    xyz=ray['positions'][hit].astype(np.float64)@pose[:,:3].astype(np.float64).T+pose[:,3].astype(np.float64)
    projected=xyz@k.astype(np.float64).T
    m.require((projected[:,2]>0).all(),'Invalid Cat FP64 projection depth')
    y,x=np.divmod(np.flatnonzero(hit),m.SIZE)
    pixels=np.stack((x+.5,y+.5),axis=1)
    fp64=float(abs(projected[:,:2]/projected[:,2:]-pixels).max())
    field='reprojection_pixels'
    limit=m.v2.TOL[field]
    m.require(saved['passed'] and geo['passed'] and all(0<=v<=limit for v in (geo[field],saved[field],fp64)),
              'Cat native, host, or FP64 reprojection exceeded the original scientific limit')
    for key,value in geo.items():
        atol=float(np.spacing(np.float32(m.SIZE))) if key==field else 2e-12
        np.testing.assert_allclose(value,saved[key],atol=atol,rtol=0,err_msg=f'Cat geometry replay {key}')
    return dict(native_fp32=saved[field],host_fp32=geo[field],independent_fp64=fp64)


def reference_verifier(witnesses):
    def replay(camera,geo,saved,ray,pose,k):
        witnesses[str(camera)]=compare_geometry(geo,saved,ray,pose,k)

    def adapt(function,edits,**bindings):
        return overlay(function,(*edits,(
            "                for key,value in geo.items():\n"
            "                    np.testing.assert_allclose(value,r['geometry'][str(c)][key],atol=2e-12,rtol=0)",
            "                replay(c,geo,r['geometry'][str(c)],ray,cal['pose'][i],cal['K'][i])")),
            m=m.v2,replay=replay,**bindings)

    return bind(old.verify_render,overlay=adapt)()


def prepare_admission(output):
    """Run the original file-only gates with one FP32 comparison corrected."""
    f=m.source_freeze()
    args=m.source_args()
    batch=Path(f['host_output'])
    p=m.v2.paths(f)
    m.require(m.digest(batch/'freeze.json')==args.freeze_sha256
              and m.digest(batch/'authorization.json')==args.authorization_sha256
              and m.read(batch/'authorization.json')==m.v2.authorization(f,args.commit,args.freeze_sha256)
              and (batch/'image-id.txt').read_text().strip()==f['image'], 'Foreign Cat v2 run')
    entry.completed_phase(batch,'reference')
    m.require(all(not (batch/phase).exists() and not (batch/f'{phase}.cid').exists() for phase in m.PHASES),
              'Cat v2 has downstream execution evidence')
    witnesses={}
    verify=reference_verifier(witnesses)
    files=('freeze.json','authorization.json','image-id.txt','reference/receipt.json',
           'reference-console.txt','reference-exit-code.txt','reference-container-absent.txt')

    def record(_original_path,value):
        m.require(set(witnesses)==set(map(str,m.PANEL)), 'Incomplete Cat reprojection replay')
        value.update(admission_status='verified_archived_reference_training_unstarted',source=vars(args),
                     source_output=str(batch),original_receipts={k:m.item(batch/k) for k in files},
                     original_offline_stop='Researcher reported an FP32 reprojection summary mismatch during verify-reference',
                     reprojection_replay=dict(rows=witnesses,original_limit=m.v2.TOL['reprojection_pixels'],
                         fp32_summary_comparison_atol=float(np.spacing(np.float32(m.SIZE)))))
        m.write(output,value)

    scope=SimpleNamespace(**{name:getattr(m.v2,name) for name in ('PANEL','SPLITS','item','PROTOCOL')},write=record)
    bind(offline.reference_admission,m=scope,verify_render=verify)(f,args,p,batch)


def admitted_reference(f,args,root,verification):
    sha=f['reference_admission']['sha256']
    m.require(verification==m.ROOT/m.ADMISSION and args.reference_verification_sha256==sha,
              'Cat archived reference admission binding differs')
    source=m.source_args()
    source.reference_verification_sha256=sha
    proof=old.admitted_reference(m.source_freeze(),source,root,verification)
    m.require(proof['support']==f['support'],'Cat archived observation inventory differs')
    return proof


def acquisition_method(function):
    return overlay(function,(("    from experiments.analyze_cat_confirmation_gate18 import admitted_reference\n",''),),
                   admitted_reference=admitted_reference)


class Acquisition(training.Acquisition):
    freeze=staticmethod(m.freeze)
    ADMISSION=m.PROTOCOL+'-archived-reference'
    runtime=acquisition_method(training.Acquisition.runtime)
    dataset=acquisition_method(training.Acquisition.dataset)


def train_arm():
    return overlay(training.train,(("args.benchmark=Path('/reference')","args.benchmark=m.archived_root(p)"),
                   ("args.admission=args.verification=Path('/reference-verification.json')",
                    "args.admission=args.verification=m.ROOT/m.ADMISSION")),Acquisition=Acquisition)


def verify_training():
    return overlay(offline.verify_training,(("batch/f'reference/view-{m.SPLITS[\"validation\"][0]}.npz'",
                   "m.archived_root(p)/f'view-{m.SPLITS[\"validation\"][0]}.npz'"),))


def verify_held():
    return overlay(offline.verify_render,(("data=m.dataset(batch/'reference')","data=m.dataset(m.archived_root(p))"),
                   ("old=numeric(batch/'reference'/f'L1-{c}-base-{grid}.npz')",
                    "old=numeric(m.archived_root(p)/f'L1-{c}-base-{grid}.npz')")))


def analyze():
    held=verify_held()

    def verified_render(f,args,p,batch,is_ref):
        if is_ref:
            root=m.archived_root(p)
            return m.read(root/'receipt.json'),m.dataset(root)
        return held(f,args,p,batch,False)

    return overlay(offline.analyze,(
        ("admitted_reference(f,args,batch/'reference',batch/'reference-verification.json')",
         "admitted_reference(f,args,m.archived_root(p),m.ROOT/m.ADMISSION)"),
        ("m.item(batch/'reference-verification.json')","f['reference_admission']"),
        ("m.item(batch/'reference/receipt.json')","m.item(m.archived_root(p)/'receipt.json')"),
    ),admitted_reference=admitted_reference,verify_training=verify_training(),verify_render=verified_render)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight',*m.PHASES,*(f'verify-{p}' for p in m.PHASES),'analyze'))
    for name in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--authorization',type=Path)
    args=parser.parse_args()
    args.freeze=m.ROOT/m.FREEZE
    f=m.freeze(args.freeze,args.freeze_sha256)
    batch=Path(f['host_output'])
    native_phase=args.phase in m.PHASES
    if args.phase!='preflight':
        args.authorization=Path('/authorization.json') if native_phase else batch/'authorization.json'
    m.require(args.authorization is not None and len(args.commit)==40 and m.digest(args.authorization)==args.authorization_sha256
              and m.read(args.authorization)==m.authorization(f,args.commit,args.freeze_sha256),
              'Exact separate Cat v3 approval required')
    args.reference_verification_sha256=f['reference_admission']['sha256']
    p=m.paths(f,native_phase)
    if native_phase:
        validate_runtime((args.authorization,*p.values()))
    m.ensure_inputs(f,p)
    archive=m.archived_root(p)
    proof=admitted_reference(f,args,archive,m.ROOT/m.ADMISSION)
    if args.phase=='preflight':
        m.require(not batch.exists() and batch.parent.is_dir(),'Fresh Cat v3 output required')
        print(batch,f['image'],sep='\n')
        for key,path in p.items():
            print(str(path)+'\t/inputs/'+key)
        return
    if native_phase:
        if args.phase=='held':
            endpoints=bind(entry.endpoint_roots)(f,args)
            validate_runtime((archive,*(root for root,_ in endpoints.values())))
            bind(native.rendering,identity_of_receipt=bind(native.identity_of_receipt))(
                f,args,p,Path('/outputs/held'),'held',archive,endpoints)
        else:
            train_arm()(f,args,p)
        return
    m.require(m.digest(batch/'freeze.json')==args.freeze_sha256
              and (batch/'image-id.txt').read_text().strip()==f['image'],'Foreign Cat v3 batch')
    if args.phase=='analyze':
        for phase in m.PHASES:
            entry.completed_phase(batch,phase)
        analyze()(f,args,p,batch)
    else:
        phase=args.phase[7:]
        entry.completed_phase(batch,phase)
        if phase=='held':
            verify_held()(f,args,p,batch,False)
        else:
            verify_training()(f,args,p,batch,phase,proof)
    print(f'Cat Gate 18 v3 {args.phase} completed')


if __name__=='__main__':
    from experiments.donut_reconstructed_geometry_v1 import interrupted
    signal.signal(signal.SIGTERM,interrupted)
    main()
