"""Freeze one Bear inner-normalization intervention and reuse the sealed control."""
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import inspect
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from benchmarks.bell_nero_gate29 import check, item, read
from experiments import bear_initialization_gate32_v3 as prior
from experiments import bear_inner_stability_gate33_train as intervention
from experiments.bell_tensor_gate16_v2 import replace
from infrastructure.signatures import require
from infrastructure.stage_sources import ROOT, digest

core = prior.core
PROTOCOL = 'bear-inner-stability-gate33-v1'
FREEZE = 'docs/protocols/BEAR_INNER_STABILITY_GATE33_V1.freeze.json'
ARM = 'm01-s3'
WORK = dict(stability_rows_per_arm=1000,forward_samples_per_row_max=81920,
            paired_v2_arm=None,paired_v2_iteration=None,paired_v2_reverse_sweeps_max=0,
            activation_triggered_reverse_sweeps=0)

if __name__=='__mp_main__':
    from infrastructure.bell_geometry_workers_v2 import bootstrap_geometry_worker
    bootstrap_geometry_worker()


@contextmanager
def binding():
    with ExitStack() as stack:
        for name,value in dict(FREEZE=FREEZE,PROTOCOL=PROTOCOL,authorization=authorization).items():
            stack.enter_context(patch.object(core,name,value))
        stack.enter_context(patch.object(core.study,'run',intervention.run))
        yield


def plan(sha):
    with binding():
        f=core.plan(sha)
    require(f['execute_arms']==[ARM] and f['supplemental']==WORK
            and f['factor_levels'][ARM]==[.1,3] and f['control']['identity']['study_arm']==ARM
            and f['variant']==intervention.VARIANT and f['inner_denominator']==intervention.DENOMINATOR
            and f['observer_ledger_sha256']==sha256(intervention.ledger_source().encode()).hexdigest()
            and f['offline']==dict(raster_ray_positions_max=11796480,distance_queries_max=3000000,
                                   held_resolution=[512,384],surface_samples_per_mesh=250000,thread_count=4)
            and f['resources']['batch_seconds']==3800 and f['resources']['verify_seconds']==1800,
            'Detached Gate 33 scientific or work definition')
    return f


def authorization(f,commit,sha):
    with patch.object(core,'PROTOCOL',PROTOCOL):
        a=prior._original_authorization(f,commit,sha)
    return dict(a,arm_order=[ARM],checkpoint_reads={ARM:[1000]},geometry_optimizer_updates_max=1000,
                reused_control=f['control'],supplemental=f['supplemental'],variant=f['variant'],
                inner_denominator=f['inner_denominator'])


def control_inputs(f):
    """Authenticate the original control's saved evidence and reuse its existing scores."""
    for name,identity in f['host_analysis_sources'].items():
        check(ROOT/name,identity)
    c=f['control']
    root=Path(c['output'])
    old=read(check(root/'freeze.json',c['freeze']))
    auth=read(check(root/'authorization.json',c['authorization']))
    expected=c['identity']
    require(c['freeze']['sha256']==expected['freeze_sha256']
            and c['authorization']['sha256']==expected['authorization_sha256']
            and auth==prior.authorization(old,expected['commit'],expected['freeze_sha256'])
            and old['output']==str(root) and old['protocol']==expected['protocol'],
            'Detached Gate 33 archived source identity')
    for k in ('bear','initial_state_sha256','factor_levels','probes','snapshots','completed_updates',
              'generated_runner_sha256','native_work_per_arm','study_work_per_arm','scan_witnesses','scientific_sources'):
        require(old[k]==f[k],'Unmatched Gate 33 scientific input '+k)
    for k in ('surface_samples_per_mesh','held_resolution','thread_count'):
        require(old['offline'][k]==f['offline'][k],'Unmatched archived scoring definition '+k)
    verifier=read(check(root/'verification.json',c['verification']))
    require(verifier['status']=='complete' and verifier['origins'][ARM]['identity']==expected
            and verifier['origins'][ARM]['root']==str(root) and verifier['analysis']==c['analysis'],
            'Unverified Gate 33 control origin')
    for name,value in c['host_records'].items():
        check(root/name,value)
    require(all((root/name).read_text().strip()=='0' for name in
                ('host-exit-code.txt','verify-exit-code.txt',f'{ARM}-exit-code.txt'))
            and (root/f'{ARM}-container-absent.txt').read_text().strip()=='absent',
            'Unclean Gate 33 control closure')
    files=verifier['verified']
    receipt=read(check(root/ARM/'receipt.json',files[f'{ARM}/receipt.json']))
    require(all(receipt[k]==v for k,v in expected.items()) and receipt['status']=='complete'
            and receipt['adam_returns']==1000 and receipt['checkpoint_loads']==1
            and receipt['cleanup_verified'] and receipt['step_1000_gate']['passed']
            and receipt['observer_version']=='native-weighted-v3' and receipt['factors']==[.1,3]
            and receipt['endpoint_checkpoint']==files[f'{ARM}/checkpoints/model.pth']
            and receipt['stability_ledger']==verifier['stability_ledgers'][ARM],
            'Detached Gate 33 archived control receipt')
    for step in f['snapshots']:
        leaf=f'snapshot-{step:04d}.npz'
        require(files[f'{ARM}/{leaf}']==receipt['snapshots'][str(step)]['identity'],'Detached archived snapshot')
        check(root/ARM/leaf,files[f'{ARM}/{leaf}'])
    ledger=check(root/ARM/prior.observer.LEDGER,receipt['stability_ledger'])
    record=read(check(root/'analysis.json',c['analysis']))['records'][ARM]
    require(record['probes']==receipt['probes'] and record['work']==receipt['study_work']
            and set(record['snapshots'])=={str(s) for s in f['snapshots']},'Detached original control scores')
    return SimpleNamespace(root=root/ARM,receipt=receipt,record=record,ledger=ledger)


def valid_inner(row):
    import math
    from numpy import float32

    denominator=intervention.DENOMINATOR if row['candidates'] else None
    mean=row['mean_hinge']
    raw=mean/denominator if denominator else 0.
    return (row['legacy_normalization_count']==int(float32(mean)>float32(1e-5))
            and row['denominator']==denominator and row['normalization_count'] is None
            and math.isclose(row['raw_loss'],raw,rel_tol=3e-6,abs_tol=2e-8))


def admission_source():
    return replace(inspect.getsource(prior.stability_admission),(
        ("r['observer_version']=='native-weighted-v3'",
         "r['observer_version']==intervention.OBSERVER and r['scientific_variant']==f['variant']\n"
         "            and r['inner_stability_denominator']==f['inner_denominator']"),
        ("m['normalization_count']==(int(m['mean_hinge']>1e-5) if name=='inner' else m['above_threshold'])",
         "(valid_inner(m) if name=='inner' else m['normalization_count']==m['above_threshold'])"),
        ("[row['step'] for row in rows]==list(range(1000)), 'Invalid all-update stability chronology'",
         "[row['step'] for row in rows]==list(range(1000))\n"
         "            and all(row['weight']==core.study.stability_weight(row['step'],3) for row in rows),\n"
         "            'Invalid all-update stability chronology or weight'"),
        ("normalization_active_updates=sum(m['normalization_count']>0 for m in measurements)",
         "legacy_count_nonzero_updates=sum(m.get('legacy_normalization_count',m['normalization_count'])>0 for m in measurements)"),
    ))


def verifier_source():
    return replace(prior.combined_source(),(
        ('    phase_rows={}',"    phase_rows={'control':control.receipt}"),
        ('    records={}',"    records={'control':control.record}"),
        ("phase_rows['m03-s3']","phase_rows['control']"),
        ("initial_snapshot(arm_origin('m03-s3')[0]/'m03-s3')","initial_snapshot(control.root)"),
        ("row['surface'] is not None for record in records.values() for row in record['snapshots'].values()",
         "row['surface'] is not None for arm in CELLS for row in records[arm]['snapshots'].values()"),
        ('factorial=contrasts','paired_contrasts=contrasts,gradient_comparison=gradient_comparison(records)'),
        ("scope='single seed, Bear development views, coarse 64-cubed early geometry'",
         "scope='Gate 33 single-seed early geometry; control scoring reused from verified Gate 32 V3'"),
    ))


def contrast(cells):
    old,new=cells['control'],cells[ARM]
    return dict(cells=cells,continuous_minus_control=None if None in (old,new) else new-old)


def gradient_comparison(records):
    from experiments.report_bear_initialization_v3 import compose
    fields=('weighted_gradient_norm','gradient_norm','weighted_loss','unweighted_loss')

    def summary(probe):
        return dict(inner={k:probe['terms']['inner'][k] for k in fields},
                    mask_L2=compose(probe,'foreground','background')[0],
                    stability_L2=compose(probe,'inner','outer')[0],
                    RGB_L2=probe['terms']['rgb']['weighted_gradient_norm'],
                    actual_SDF_delta_L2=probe['SDF_update_norm'],
                    Adam_exp_avg_norm=probe['Adam_exp_avg_norm'],
                    Adam_exp_avg_sq_norm=probe['Adam_exp_avg_sq_norm'],
                    Adam_steps=probe['Adam_steps'],LR=probe['LR'],
                    stability=probe['stability_activation'])
    return [dict(step=a['step'],control=summary(a),continuous=summary(b))
            for a,b in zip(records['control']['probes'],records[ARM]['probes'])]


def figure(path,records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from experiments.report_bear_initialization_v3 import compose
    fig,axs=plt.subplots(2,2,figsize=(8.7,6),layout='constrained')
    for key,label in (('control','Legacy normalization'),(ARM,'Continuous normalization')):
        record=records[key]
        steps=list(core.study.SNAPSHOTS)
        shots=[record['snapshots'][str(step)] for step in steps]
        probes=record['probes']
        axs[0,0].plot(steps,[r['held_pooled_support']['IoU'] for r in shots],'o-',label=label,ms=3)
        axs[0,1].plot(steps,[r['pooled_regions']['tray_floor']['missing'] for r in shots],'o-',ms=3)
        axs[1,0].plot(core.study.PROBES,[compose(p,'inner','outer')[0] for p in probes],'o',ms=4)
        axs[1,1].plot(core.study.PROBES,[p['SDF_update_norm'] for p in probes],'o',ms=4)
    axs[1,0].set_yscale('symlog',linthresh=.01)
    axs[1,0].set_ylim(bottom=0)
    axs[0,0].legend(frameon=False,fontsize=8)
    for axis,title in zip(axs.flat,('Held silhouette IoU','Missing tray-floor rays',
                                  'Combined stability gradient L2','Adam SDF displacement L2')):
        axis.set_title(title)
        axis.set_xlabel('Completed updates' if axis in axs[0] else 'Pre-update iteration')
    fig.savefig(path)
    plt.close(fig)


def hinge_summary(ledger,name):
    import numpy as np
    from experiments.report_bear_initialization_v3 import activation

    summary=activation(ledger,name)
    rows=[z[name] for z in ledger]
    positive=[z for z in rows if z['positive']]
    summary.update(candidate_points=sum(z['candidates'] for z in rows),
                   positive_points=sum(z['positive'] for z in rows),
                   above_threshold_points=sum(z['above_threshold'] for z in rows),
                   active_update_p05_median_p95={k:np.quantile([z[k] for z in positive],[.05,.5,.95]).tolist()
                           if positive else None for k in ('mean_hinge','maximum_hinge','raw_loss','weighted_loss')})
    return summary


def verify(f,args,batch):
    from experiments import analyze_bear_initialization_gate32 as scoring
    import json

    control=control_inputs(f)
    receipt=read(batch/ARM/'receipt.json')
    require(all(receipt[k]==control.receipt[k] for k in
                ('effective_trainer','effective_renderer','effective_shader','scheduler','optimizer_defaults')),
            'Gate 33 changes effective configuration outside the inner reduction')
    source,admit=verifier_source(),admission_source()
    require(sha256(source.encode()).hexdigest()==f['paired_verifier_sha256']
            and sha256(admit.encode()).hexdigest()==f['ledger_verifier_sha256'],
            'Detached Gate 33 verifier')
    ns=dict(vars(prior),intervention=intervention,valid_inner=valid_inner)
    exec(compile(admit,'gate33-stability-admission','exec'),ns)
    counts,ledger=ns['stability_admission'](f,batch,ARM)
    ledgers={}
    for name,path in (('control',control.ledger),(ARM,batch/ARM/prior.observer.LEDGER)):
        with path.open() as stream:
            ledgers[name]=[json.loads(line) for line in stream]
    # Summarize the original scalar switch's counterfactual on actual treatment points.
    treatment=ledgers[ARM]
    inner=[dict(z,inner=dict(z['inner'],normalization_count=z['inner']['legacy_normalization_count']))
           for z in treatment]
    stability=dict(control={n:hinge_summary(ledgers['control'],n) for n in ('inner','outer')},
                   continuous=dict(native_counts=counts,legacy_switch_on_treatment_points=hinge_summary(inner,'inner'),
                                   unchanged_outer=hinge_summary(treatment,'outer'),denominator=f['inner_denominator'],
                                   iteration_749=treatment[749]),control_iteration_749=ledgers['control'][749])
    origins={'control':dict(root=str(control.root.parent),identity=f['control']['identity']),
             ARM:dict(root=str(batch),identity=core.identities(f,args,ARM))}
    ns=dict(vars(scoring),control=control,CELLS=(ARM,),identities=core.identities,
            arm_origin=lambda arm:(batch,origins[arm]['identity']),origins=origins,
            stability=stability,stability_ledgers={'control':item(control.ledger),ARM:ledger},
            factorial=contrast,figure=figure,gradient_comparison=gradient_comparison)
    exec(compile(source,'gate33-paired-verifier','exec'),ns)
    ns['verify'](f,args,batch)


main=FunctionType(prior.main.__code__,dict(prior.main.__globals__,REMAINING=(ARM,),plan=plan,binding=binding,
                  archived_inputs=control_inputs,verify=verify,__doc__=__doc__))

if __name__=='__main__':
    main()
