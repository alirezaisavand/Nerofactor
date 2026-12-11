"""Gate 32 remaining histories and mixed-provenance factorial verification."""
import argparse
from contextlib import ExitStack, contextmanager
from importlib.metadata import version
import inspect
import json
import math
import os
from pathlib import Path
from subprocess import check_output
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from benchmarks.bell_nero_gate29 import check, item, read
from experiments import bear_initialization_gate32 as core
from experiments import bear_initialization_gate32_v2 as v2
from experiments import bear_initialization_gate32_observer_v3 as observer
from experiments.bell_tensor_gate16_v2 import replace
from infrastructure.signatures import require
from infrastructure.stage_sources import ROOT, digest

PROTOCOL='bear-initialization-gate32-v3'
FREEZE='docs/protocols/BEAR_INITIALIZATION_GATE32_V3.freeze.json'
ARCHIVED=('m03-s3','m03-s1')
REMAINING=('m01-s3','m01-s1','m10-s3','m10-s1')
_original_authorization=core.authorization

if __name__=='__mp_main__':
    from infrastructure.bell_geometry_workers_v2 import bootstrap_geometry_worker
    bootstrap_geometry_worker()


@contextmanager
def binding():
    with ExitStack() as stack:
        for name,value in dict(FREEZE=FREEZE,PROTOCOL=PROTOCOL,authorization=authorization).items():
            stack.enter_context(patch.object(core,name,value))
        stack.enter_context(patch.object(core.study,'run',observer.run))
        yield


def plan(sha):
    with binding():
        f=core.plan(sha)
    require(tuple(f['arms'])==ARCHIVED+REMAINING and tuple(f['execute_arms'])==REMAINING
            and tuple(f['archive']['arms'])==ARCHIVED and f['archive']['protocol']==v2.PROTOCOL
            and f['supplemental']==dict(stability_rows_per_arm=1000,forward_samples_per_row_max=81920,
                                       paired_v2_arm='m01-s3',paired_v2_iteration=749,
                                       paired_v2_reverse_sweeps_max=8,activation_triggered_reverse_sweeps=0)
            and f['resources']['batch_seconds']==15200,
            'Detached Gate 32 continuation inventory')
    return f


def authorization(f,commit,sha):
    with patch.object(core,'PROTOCOL',PROTOCOL):
        a=_original_authorization(f,commit,sha)
    return dict(a,arm_order=f['execute_arms'],checkpoint_reads={arm:[1000] for arm in REMAINING},
                reused=f['archive'],supplemental=f['supplemental'],geometry_optimizer_updates_max=4000)


def archived_inputs(f):
    spec=f['archive']
    root=Path(spec['output'])
    seal=read(check(ROOT/spec['manifest_path'],spec['manifest']))
    keys=('output','protocol','commit','freeze_sha256','authorization_sha256')
    require(all(seal[k]==spec[k] for k in keys) and seal['host_exit']==1
            and not seal['full_offline_verifier_started']
            and all(seal['arm_completion'][arm]=='complete' for arm in ARCHIVED)
            and seal['arm_completion']['m01-s3']=='failed','Detached Gate 32 V2 publication')
    old=read(check(root/'freeze.json',seal['artifacts']['freeze.json']))
    auth=read(check(root/'authorization.json',seal['artifacts']['authorization.json']))
    with v2.binding():
        expected=_original_authorization(old,spec['commit'],spec['freeze_sha256'])
    require(digest(root/'freeze.json')==spec['freeze_sha256']
            and digest(root/'authorization.json')==spec['authorization_sha256']
            and old['output']==str(root) and auth==expected,
            'Detached Gate 32 V2 authorization')
    same=('bear','completed_updates','scientific_sources','initial_state_sha256','probes','snapshots','factor_levels',
          'native_work_per_arm','study_work_per_arm','offline','scan_witnesses','generated_runner_sha256')
    require(all(f[k]==old[k] for k in same),'Gate 32 continuation scientifically incompatible with V2')
    for arm in ARCHIVED:
        for name in (f'{arm}/receipt.json',f'{arm}/continuation-state.json',f'{arm}/continuation-rng.npz',
                     f'{arm}-exit-code.txt',f'{arm}-container-absent.txt',
                     *(f'{arm}/snapshot-{s:04d}.npz' for s in f['snapshots'])):
            check(root/name,seal['artifacts'][name])
        require(read(root/arm/'receipt.json')['endpoint_checkpoint']==seal['artifacts'][f'{arm}/checkpoints/model.pth'],
                'Detached V2 endpoint identity')
    return root


def stability_admission(f,batch,arm):
    root=batch/arm
    r=read(root/'receipt.json')
    supplemental=f['supplemental']
    paired_max=supplemental['paired_v2_reverse_sweeps_max']
    require(r['observer_version']=='native-weighted-v3' and r['stability_rows']==1000
            and 0<=r['paired_v2_reverse_sweeps']<=paired_max and all(p['passed'] for p in r['probes']),
            'Incomplete Gate 32 observer admission')
    compared=[p for p in r['probes'] if 'paired_v2_comparison' in p]
    require(len(compared)==int(arm==supplemental['paired_v2_arm']) and
            (not compared or (compared[0]['step']==supplemental['paired_v2_iteration']
             and r['paired_v2_reverse_sweeps']==compared[0]['paired_v2_terms']['additional_reverse_sweeps']))
            and (compared or r['paired_v2_reverse_sweeps']==0),'Detached paired probe accounting')
    with check(root/observer.LEDGER,r['stability_ledger']).open() as stream:
        rows=[json.loads(line) for line in stream]
    require([row['step'] for row in rows]==list(range(1000)), 'Invalid all-update stability chronology')
    require(all(rows[p['step']]==p['stability_activation'] for p in r['probes']),
            'Fixed probe stability differs from all-update ledger')
    counts={}
    for name in ('inner','outer'):
        measurements=[row[name] for row in rows]
        require(all(0<=m['above_threshold']<=m['positive']<=m['candidates']<=supplemental['forward_samples_per_row_max']
                and m['nonfinite']==0 and m['raw_loss'] is not None and m['weighted_loss'] is not None
                and m['maximum_hinge'] is not None and m['mean_hinge'] is not None
                and m['normalization_count']==(int(m['mean_hinge']>1e-5) if name=='inner' else m['above_threshold'])
                for m in measurements),'Invalid Gate 32 stability counts or reduction')
        require(all(math.isclose(row[name]['weighted_loss'],row[name]['raw_loss']*row['weight'],
                                 rel_tol=3e-6,abs_tol=2e-8) for row in rows),
                'Detached Gate 32 native stability reduction')
        counts[name]=dict(positive_updates=sum(m['positive']>0 for m in measurements),
                          above_threshold_updates=sum(m['above_threshold']>0 for m in measurements),
                          normalization_active_updates=sum(m['normalization_count']>0 for m in measurements),
                          weighted_nonzero_updates=sum(m['weighted_loss']>0 for m in measurements),
                          maximum_hinge=max(m['maximum_hinge'] for m in measurements))
    return counts,r['stability_ledger']


def combined_source():
    from experiments.analyze_bear_initialization_gate32 import verify
    return replace(inspect.getsource(verify),(
        ('    from experiments.bear_initialization_gate32 import identities\n',''),
        ('        root=batch/arm','        origin,expected=arm_origin(arm)\n        root=origin/arm'),
        ('identities(plan,args,arm).items()', 'expected.items()'),
        ("(batch/f'{arm}-exit-code.txt')","(origin/f'{arm}-exit-code.txt')"),
        ("(batch/f'{arm}-container-absent.txt')","(origin/f'{arm}-container-absent.txt')"),
        ("        check(root/'checkpoints/model.pth',receipt['endpoint_checkpoint'])",
         "        if origin==batch:\n            check(root/'checkpoints/model.pth',receipt['endpoint_checkpoint'])"),
        ("        summary_files.update({f'{arm}/{name}':item(root/name) for name in names})",
         "        summary_files.update({f'{arm}/{name}':receipt['endpoint_checkpoint']\n"
         "                              if origin!=batch and name=='checkpoints/model.pth' else item(root/name)\n"
         "                              for name in names})"),
        ("    anchor=initial_snapshot(batch/'m03-s3')","    anchor=initial_snapshot(arm_origin('m03-s3')[0]/'m03-s3')"),
        ('initial_snapshot(batch/arm)','initial_snapshot(arm_origin(arm)[0]/arm)'),
        ('out,dict(records=records,factorial=contrasts,','out,dict(records=records,factorial=contrasts,origins=origins,stability=stability,'),
        ('trajectories=item(plot),verified=summary_files))',
         'trajectories=item(plot),verified=summary_files,origins=origins,stability_ledgers=stability_ledgers))'),
    ))


def verify(f,args,batch):
    from experiments import analyze_bear_initialization_gate32 as score

    old=archived_inputs(f)
    stability={}
    ledgers={}
    for arm in REMAINING:
        stability[arm],ledgers[arm]=stability_admission(f,batch,arm)
    spec=f['archive']
    old_args=SimpleNamespace(**{k:spec[k] for k in ('commit','freeze_sha256','authorization_sha256')})
    origins={}
    for arm in f['arms']:
        if arm in ARCHIVED:
            with v2.binding():
                old_id=core.identities(f,old_args,arm)
            origins[arm]=dict(root=str(old),identity=old_id,observer='V2 reconstructed reductions')
        else:
            origins[arm]=dict(root=str(batch),identity=core.identities(f,args,arm),observer='V3 native weighted terms')
    def arm_origin(arm):
        record=origins[arm]
        return Path(record['root']),record['identity']
    native=combined_source()
    from hashlib import sha256
    require(sha256(native.encode()).hexdigest()==f['combined_verifier_sha256'],'Detached combined Gate 32 verifier')
    ns=dict(vars(score),identities=core.identities,arm_origin=arm_origin,origins=origins,
            stability=stability,stability_ledgers=ledgers)
    exec(compile(native,'gate32-v3-combined-verifier','exec'),ns)
    ns['verify'](f,args,batch)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','stage','verify',*REMAINING))
    for key in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+key,required=True)
    parser.add_argument('--authorization',type=Path)
    args=parser.parse_args()
    f=plan(args.freeze_sha256)
    with binding():
        if args.phase in REMAINING:
            core.native(f,args)
            return
        batch=Path(f['output'])
        core.approval(f,args,args.authorization or batch/'authorization.json')
        require(check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==args.commit
                and not check_output(['git','status','--porcelain'],cwd=ROOT),'Gate 32 requires clean exact source')
        if args.phase=='preflight':
            require(not os.path.lexists(batch),'Gate 32 output already consumed')
            core.common_checks(f)
            archived_inputs(f)
            l=f['resources']
            for value in (batch,f['bear']['image'],f['bear']['acquisition_root'],f['bear']['jit_cache_root'],
                          l['batch_seconds'],l['geometry_train_outer_seconds'],l['geometry_train_inner_seconds'],
                          l['verify_seconds'],*REMAINING):
                print(value)
            return
        require(digest(batch/'freeze.json')==args.freeze_sha256,'Detached Gate 32 host staging')
        if args.phase=='stage':
            core.stage(f,batch)
        else:
            require({n:version(n) for n in f['cpu_runtime']}==f['cpu_runtime']
                    and (batch/'image-id.txt').read_text().strip()==f['bear']['image'],
                    'Detached CPU environment or native image')
            verify(f,args,batch)


if __name__=='__main__':
    main()
