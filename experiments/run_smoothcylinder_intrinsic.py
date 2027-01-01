"""Persistent native T-A screen with one intrinsic derivative and archived control."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import run_smoothcylinder_normal as previous
from experiments import smoothcylinder_intrinsic_train as native
from infrastructure.signatures import require

g=previous.g
ROOT=previous.ROOT
transfer=previous.transfer
FREEZE='docs/protocols/SMOOTHCYLINDER_INTRINSIC_SCREEN_V1.freeze.json'
PROTOCOL='smoothcylinder-intrinsic-screen-v1'
OUTPUT=Path('/home/isavand/paper/evidence/smoothcylinder-intrinsic-screen-v1-537e2d6b8e89468086c6c223a38c75aa')
ENTRY='experiments/run_smoothcylinder_intrinsic.py'
LAUNCH='experiments/run_smoothcylinder_intrinsic.sh'
PHASES=('T-A/train','pair','T-A/evaluate','verify')
GUARDS=dict(validation_PSNR_harm_dB=1.,regional_recall_harm=.02)

if __name__=='__mp_main__':
    previous.legacy.native.activate_official()


def authorization(f,commit,digest):
    return dict(approved=True,launches=1,retries=0,protocol=PROTOCOL,commit=commit,freeze_sha256=digest,
                output=f['output'],phases=list(PHASES),image=f['image'],work=f['work'],resources=f['resources'],
                scoring=f['scoring'],intrinsic=f['intrinsic'],control=f['control'],
                acquisition_seal=f['acquisition_seal'],owned_checkpoint_reads=previous.READS,
                historical_checkpoint_reads=0,external_normal_calls=0)


def approval(f,args,path):
    require(g.digest(path)==args.authorization_sha256 and g.read(path)==authorization(f,args.commit,args.freeze_sha256),
            'Exact Smoothcylinder intrinsic-screen authorization required')


def load_plan(digest):
    with patch.multiple(previous,FREEZE=FREEZE,PROTOCOL=PROTOCOL,OUTPUT=OUTPUT):
        f=previous.load_plan(digest)
    require(f['intrinsic']==native.policy() and f['scoring']['nonharm']==GUARDS,'Detached intrinsic screen policy')
    return f


def preflight(f):
    old=g.read(g.check(ROOT/transfer.FREEZE,f['project_files'][transfer.FREEZE]))
    projected=dict(old,output=str(OUTPUT),resources=f['resources'])
    with patch.multiple(transfer,proposal=lambda:projected,OUTPUT=OUTPUT):
        transfer.preflight(projected)
    previous.historical(f)


def stage(f):
    with patch.multiple(previous,OUTPUT=OUTPUT,FREEZE=FREEZE):
        previous.stage(f)


def native_entry():
    with patch.object(previous,'approval',approval),patch.object(previous.training,'train',native.train):
        return previous.native_entry()


def compare(summary,f):
    from experiments import score_smoothcylinder_normal as score

    r=score.comparison(summary,f)
    before=summary['validation']['Control'][-1]['PSNR']
    after=summary['validation']['guided'][-1]['PSNR']
    changes={}
    for name in ('sidewall','rim_band'):
        old,new=(summary['own'][key][name] for key in ('Control-50000','T-A-50000'))
        require(old['reference']==new['reference']>0,'Regional reference support changed')
        changes[name]=(new['paired']-old['paired'])/old['reference']
    r['validation_PSNR_change_dB']=after-before
    r['regional_recall_change']=changes
    guard=f['scoring']['nonharm']
    if (after-before < -guard['validation_PSNR_harm_dB']
            or any(x < -guard['regional_recall_harm'] for x in changes.values())):
        r['decision']='harmful'
    return r


def verify(f,args,root):
    from experiments import score_smoothcylinder_normal as score

    bind=previous.training.sphere.parent.bind_method
    adapted=bind(score.run,[
        ("evaluation=g.item(evroot/'evaluation.json'),prior=g.item(root/'prior-admission.json'),\n"
         "                control=f['control'],orientation=train['orientation'])",
         "evaluation=g.item(evroot/'evaluation.json'),control=f['control'],intrinsic=train['intrinsic'],\n"
         "                intrinsic_diagnostics=g.item(train_path/'intrinsic.jsonl'))"),
    ],comparison=compare)
    adapted(f,args,root)


def launcher():
    body=transfer.launcher()
    replacements=((transfer.ENTRY,ENTRY),(transfer.FREEZE,FREEZE),(transfer.LAUNCH,LAUNCH),
                  ('SMOOTHCYLINDER_TRANSFER_AUTH','SMOOTHCYLINDER_INTRINSIC_AUTH'),
                  ('300600s','32400s'),('launch T-A train 129600 129540','launch T-A train 21600 21540'),
                  ('10800 10740','3600 3540'),('for arm in N-A T-A; do','for arm in T-A; do'),
                  ('cpu_phase verify 14400','cpu_phase verify 3600'),('cpu_phase pair 3600','cpu_phase pair 600'))
    for old,new in replacements:
        require(body.count(old)==(2 if old=='SMOOTHCYLINDER_TRANSFER_AUTH' else 1),'Intrinsic launcher source differs')
        body=body.replace(old,new)
    start=body.index('launch N-A train')
    end=body.index('# Verify paired initialization',start)
    return body[:start]+body[end:]


def main():
    if sys.argv[1:]==['launcher']:
        print(launcher(),end='')
        return
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','stage','train','pair','evaluate','verify'))
    parser.add_argument('--arm',choices=('T-A',))
    for key in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+key,required=True)
    parser.add_argument('--authorization',type=Path)
    args=parser.parse_args()
    f=load_plan(args.freeze_sha256)
    if args.phase in ('train','evaluate'):
        require(args.arm=='T-A','Expected the intrinsic T-A history')
        native_entry()(f,args)
        return
    transfer.base.clean(args.commit)
    approval(f,args,args.authorization or OUTPUT/'authorization.json')
    if args.phase in ('preflight','stage'):
        (preflight if args.phase=='preflight' else stage)(f)
        for value in (OUTPUT,f['image'],OUTPUT/'rgb',OUTPUT/'rgb',f['outside_mask_path'],f['jit_cache_root']):
            print(value)
    elif args.phase=='pair':
        with patch.object(previous,'OUTPUT',OUTPUT):
            previous.pairing(f,args)
    else:
        verify(f,args,OUTPUT)


if __name__=='__main__':
    main()
