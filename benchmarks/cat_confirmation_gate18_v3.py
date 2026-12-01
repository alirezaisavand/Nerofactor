"""Reuse the verified Gate 18 v2 reference and authorize only the unstarted work."""
from pathlib import Path
from types import SimpleNamespace

from benchmarks import cat_confirmation_gate18_v2 as v2

ROOT,read,write,item,check,digest,require=(v2.ROOT,v2.read,v2.write,v2.item,v2.check,v2.digest,v2.require)
PROTOCOL='cat-independent-material-confirmation-gate18-v3'
FREEZE='docs/protocols/CAT_INDEPENDENT_CONFIRMATION_GATE18_V3.freeze.json'
ADMISSION='docs/results/publication_gate18/reference-admission-v1/admission.json'
V2_SHA='397b6d28a84eae0670249c1999239fb31018e862f1bc7f94c7cad58c4323a160'
V2_COMMIT='beea00d93177d1f8ec540c8356ceeaa25a1e6949'
V2_AUTH='8f817f8ae11c8c58f64465eb7f86e3e78f83e273b78b60b2283f74b2f4500428'
PHASES=(*v2.ARMS,'held')
SOURCES=(v2.FREEZE,ADMISSION,'benchmarks/cat_confirmation_gate18_v3.py','experiments/cat_confirmation_gate18_v3.py',
         'experiments/run_cat_confirmation_gate18_v3.sh','tests/scientific/test_cat_confirmation_gate18_v3.py',
         'docs/protocols/CAT_INDEPENDENT_CONFIRMATION_GATE18_V3.md')


def __getattr__(name):
    return getattr(v2,name)


def source_freeze():
    return v2.freeze(ROOT/v2.FREEZE,V2_SHA)


def source_args():
    return SimpleNamespace(commit=V2_COMMIT,freeze_sha256=V2_SHA,authorization_sha256=V2_AUTH)


def definition(out):
    old=source_freeze()
    a=read(ROOT/ADMISSION)
    require(a['admission_status']=='verified_archived_reference_training_unstarted' and a['source']==vars(source_args())
            and a['source_output']==old['host_output'] and a['zero_native_models']
            and a['support']['splits']==old['splits'],'Cat reference admission differs')
    support=a['support']
    counts=support['view_counts']
    require(len(counts)==len(v2.PANEL) and sum(counts)==support['evaluation_observations'],'Cat admitted support differs')
    arms={k:dict(r,protocol=PROTOCOL,work_ceiling=v2.support_work(counts,k)) for k,r in old['arms'].items()}
    held=sum(n for c,n in zip(v2.PANEL,counts) if c in v2.HELD)
    return dict(old,protocol=PROTOCOL,host_output=str(out),phases=list(PHASES),arms=arms,
                reference_work=dict.fromkeys(old['reference_work'],0),reference_admission=item(ROOT/ADMISSION),
                completed_v2=old['host_output'],support=support,
                held_work={k:v2.g16.g15.angular_work(held,v2.HELD_REFINE,len(roles)) for k,roles in v2.ROLES.items()},
                resources=dict(old['resources'],whole_seconds=39600),sources={name:digest(ROOT/name) for name in SOURCES})


def freeze(path,sha):
    require(path==ROOT/FREEZE and digest(path)==sha,'Foreign Cat Gate 18 v3 freeze')
    f=read(path)
    path_out=Path(f['host_output'])
    require(path_out.resolve()==path_out and path_out.parent==Path('/home/isavand/paper/evidence')
            and path_out.name.startswith('cat-confirmation-gate18-v3-') and f==definition(path_out),'Cat v3 freeze differs')
    return f


def authorization(f,commit,sha):
    return dict(v2.v1.authorization(f,commit,sha),protocol=PROTOCOL,camera_numeric_decodes=0,
                archived_reference=f['reference_admission'],archived_reference_path=f['completed_v2'],
                new_reference_generation=False)


def paths(f,native=False):
    return dict(v2.paths(f,native),completed_v2=Path('/inputs/completed_v2') if native else Path(f['completed_v2']))


def archived_root(p):
    return p['completed_v2']/'reference'


def ensure_inputs(f,p):
    inv=v2.ensure_inputs(f,p)
    a=read(check(ROOT/ADMISSION,f['reference_admission']))
    for name,identity in a['original_receipts'].items():
        check(p['completed_v2']/name,identity)
    return inv
