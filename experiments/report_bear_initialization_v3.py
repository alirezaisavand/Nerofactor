"""Report the completed or preserved partial Gate 32 V3 diagnostic evidence."""
import argparse
import csv
from math import sqrt
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from benchmarks.bell_nero_gate29 import check, item, read, write
from experiments.analyze_bear_material_100k import rows
from experiments.bear_initialization_gate32_v3 import ARCHIVED, REMAINING, archived_inputs
from infrastructure.signatures import require

COLORS=dict(m01='#0072b2',m03='#009e73',m10='#d55e00')
PARTS=('whole','tray_floor','tray_inner_walls','tray_rim','bear_body')


def activation_intervals(mask):
    indices=np.flatnonzero(mask)
    parts=np.split(indices,np.flatnonzero(np.diff(indices)!=1)+1)
    return [[int(x[0]),int(x[-1])+1] for x in parts if x.size]


def activation(ledger,name):
    measurements=[r[name] for r in ledger]
    weighted=[r['weighted_loss'] for r in measurements]
    mean=[r['mean_hinge'] for r in measurements]
    intervals={key:activation_intervals([r[key]>0 for r in measurements])
               for key in ('positive','above_threshold','normalization_count')}
    intervals['weighted_nonzero']=activation_intervals([v is not None and v>0 for v in weighted])
    intervals['nonfinite']=activation_intervals([r['nonfinite']>0 for r in measurements])
    active_mean=[m for r,m in zip(measurements,mean) if r['positive'] and m is not None]
    counts={k:sum(b-a for a,b in bounds) for k,bounds in intervals.items()}
    max_or_none=lambda series:max((v for v in series if v is not None),default=None)
    return dict(captured_updates=len(ledger),active_intervals_zero_based_half_open=intervals,
                updates_by_measure=counts,maximum_hinge=max_or_none([r['maximum_hinge'] for r in measurements]),
                maximum_mean_hinge=max_or_none(mean),max_weighted_loss=max_or_none(weighted),
                closest_active_mean_to_inner_switch=min((abs(v-1e-5) for v in active_mean),default=None)
                if name=='inner' else None)


def compose(probe,left,right):
    parts=[probe['terms'][x]['weighted_gradient_norm'] for x in (left,right)]
    cosine=probe['cosines'][f'{left}__{right}']
    return sqrt(max(0.,sum(v*v for v in parts)+2*parts[0]*parts[1]*(cosine or 0.))),sum(parts),cosine


def marginal(contrast):
    y=contrast['cells']
    if any(value is None for value in y.values()):
        return None
    means={m:(y[f'm{m}-s3']+y[f'm{m}-s1'])/2 for m in ('01','03','10')}
    return dict(mask_mean_over_both_stabilities=means,
                mask_vs_03={m:means[m]-means['03'] for m in ('01','10')},
                stability_3_minus_1_mean_over_masks=sum(contrast['stability_3_minus_1'].values())/3)


def paired_grids(batch,archive,plan,verified):
    pairs={}
    for mask in ('m01','m03','m10'):
        root=archive if mask=='m03' else batch
        pairs[mask]={}
        for step in plan['snapshots']:
            fields=[]
            for stability in (3,1):
                leaf=f'{mask}-s{stability}/snapshot-{step:04d}.npz'
                with np.load(check(root/leaf,verified[leaf]),allow_pickle=False) as data:
                    fields.append(data['raw_SDF'])
            x,y=fields
            pairs[mask][str(step)]=dict(exact_equal=bool(np.array_equal(x,y)),
                sign_disagreement=int(np.count_nonzero((x<0)!=(y<0))),
                max_abs_change=float(np.max(abs(x-y))),grid_nodes=x.size)
    return pairs


def report(batch,out):
    f=read(batch/'freeze.json')
    exit_code=int((batch/'host-exit-code.txt').read_text())
    archive=archived_inputs(f)
    complete=exit_code==0
    if complete:
        verifier=read(batch/'verification.json')
        require(verifier['status']=='complete' and (batch/'verify-exit-code.txt').read_text().strip()=='0',
                'Gate 32 combined verifier incomplete')
        science=read(check(batch/'analysis.json',verifier['analysis']))
    else:
        science=None
    records={}
    ledgers={}
    gradients=[]
    for arm in (*ARCHIVED,*REMAINING):
        root=(archive if arm in ARCHIVED else batch)/arm
        if not (root/'receipt.json').exists():
            records[arm]=dict(status='unstarted_or_no_receipt',observer='V3')
            continue
        receipt=read(root/'receipt.json')
        archived=arm in ARCHIVED
        origin='V2' if archived else 'V3'
        entry=dict(status=receipt['status'],observer=origin,optimizer_updates=receipt['adam_returns'],
                   wall_seconds=receipt['wall_seconds'],work=receipt['study_work'],
                   error=receipt.get('error'),owned_checkpoint_reads=receipt.get('checkpoint_loads',0))
        pairs=[r for r in receipt['probes'] if 'paired_v2_comparison' in r]
        if 'failed_gradient_probe' in receipt:
            v=receipt['failed_gradient_probe']
            entry['failed_probe']=read(check(root/v['path'],v['identity']))
            if 'paired_v2_comparison' in entry['failed_probe']:
                pairs.append(entry['failed_probe'])
        if pairs:
            require(len(pairs)==1 and pairs[0]['step']==749,'Detached supplemental gradient comparison')
            q=pairs[0]
            current={k:q[k] for k in ('gradient_sum_error','gradient_sum_tolerance','native_gradient_norm',
                                      'summed_gradient_norm','relative_residual','passed')}
            entry['paired_iteration_749']=dict(v2=q['paired_v2_comparison'],v3=current,
                                              stability=q['stability_activation'])
        for z in receipt['probes']:
            mask,mask_sum,c=compose(z,'foreground','background')
            stable,stable_sum,s=compose(z,'inner','outer')
            gradients.append(dict(arm=arm,observer=origin,step=z['step'],
                foreground=z['terms']['foreground']['weighted_gradient_norm'],
                background=z['terms']['background']['weighted_gradient_norm'],
                mask_norm=mask,mask_sum_component_norms=mask_sum,foreground_background_cosine=c,
                stability_norm=stable,stability_sum_component_norms=stable_sum,inner_outer_cosine=s,
                mask_stability_cosine=z['cosines']['mask__stability'],native_norm=z['native_gradient_norm'],
                gradient_sum_residual=z['gradient_sum_error'],tolerance=z['gradient_sum_tolerance'],
                actual_SDF_update_norm=z['SDF_update_norm']))
        if not archived and (root/'stability-activation.jsonl').exists():
            path=root/'stability-activation.jsonl'
            if 'stability_ledger' in receipt:
                check(path,receipt['stability_ledger'])
            ledger=rows(path)
            require([x['step'] for x in ledger]==list(range(len(ledger))),
                    'Detached stability chronology')
            ledgers[arm]=ledger
            entry['stability']={name:activation(ledger,name) for name in ('inner','outer')}
            entry['stability_ledger']=item(path)
        records[arm]=entry
    write(out/'stability-and-gradients.json',dict(host_exit=exit_code,combined_verifier_complete=complete,
        arms=records,gradients=gradients,observer_scope='V2 and V3 measured fixed probes. All-update logging is V3 only.',
        geometry_by_snapshot=None if science is None else {
            arm:{step:{k:s[k] for k in ('held_pooled_support','pooled_regions','surface','topology','opacity') if k in s}
                 for step,s in record['snapshots'].items()}
            for arm,record in science['records'].items()},
        factorial_by_snapshot=None if science is None else science['factorial'],
        marginal_effects_by_snapshot=None if science is None else
            {step:{metric:marginal(c) for metric,c in comparisons.items()}
             for step,comparisons in science['factorial'].items()},
        paired_sdf_grids=None if science is None else paired_grids(batch,archive,f,verifier['verified']),
        frozen_offline_work=None if science is None else science['offline_work']))
    with (out/'fixed-probe-gradients.csv').open('x') as stream:
        if gradients:
            writer=csv.DictWriter(stream,fieldnames=list(gradients[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(gradients)
    if gradients:
        figures(out,ledgers,gradients,science)


def arm_style(arm):
    m,s=arm.split('-')
    return dict(color=COLORS[m],linestyle='-' if s=='s3' else '--',label=arm)


def figures(out,ledgers,gradients,science):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,ax=plt.subplots(2,2,figsize=(9.6,6.3),layout='constrained')
    for arm in (*ARCHIVED,*REMAINING):
        group=[r for r in gradients if r['arm']==arm]
        if group:
            for axis,key in ((ax[0,0],'mask_norm'),(ax[0,1],'stability_norm'),(ax[1,0],'foreground_background_cosine')):
                style=arm_style(arm)
                if key=='stability_norm':
                    style['linestyle']='none'
                axis.plot([z['step'] for z in group],[z[key] for z in group],marker='o',ms=3,**style)
        if arm in ledgers:
            active=[z for z in ledgers[arm] if z['inner']['positive']]
            style=arm_style(arm)
            ax[1,1].scatter([z['step'] for z in active],[z['inner']['mean_hinge'] for z in active],
                            color=style['color'],label=arm,marker='o' if style['linestyle']=='-' else 'x',s=16)
    ax[1,1].axhline(1e-5,color='.4',linewidth=.8,linestyle=':')
    for axis,title in zip(ax.flat,('Combined mask gradient L2','Combined stability gradient L2',
                                  'Foreground–background cosine','Inner mean hinge (V3 only)')):
        axis.set_title(title)
        axis.set_xlim(-15,1015)
        axis.set_xlabel('Pre-update iteration')
        axis.grid(alpha=.15)
    ax[0,0].legend(frameon=False,fontsize=8,ncol=2)
    ax[0,1].set_yscale('symlog',linthresh=.1)
    ax[0,1].set_ylim(0,400)
    ax[1,1].set_yscale('symlog',linthresh=1e-6)
    ax[1,1].set_ylim(bottom=0)
    fig.savefig(out/'stability-activation-gradients.pdf')
    plt.close(fig)

    if science is None:
        return
    fig,ax=plt.subplots(3,len(PARTS),figsize=(14,8.4),sharex=True,layout='constrained')
    for arm,data in science['records'].items():
        snapshots=sorted((int(t),s) for t,s in data['snapshots'].items())
        steps=[t for t,_ in snapshots]
        for i,part in enumerate(PARTS):
            scores=[s['pooled_regions'][part] for _,s in snapshots]
            ax[0,i].plot(steps,[s['missing']/max(1,s['reference']) for s in scores],**arm_style(arm))
            for j,k in ((1,'absolute_depth'),(2,'signed_normal_degrees')):
                values=[(s[k]['quantiles'] or [np.nan])[0] for s in scores]
                ax[j,i].plot(steps,values,**arm_style(arm))
            ax[0,i].set_title(part.replace('_',' ').capitalize())
            ax[2,i].set_xlabel('Completed updates')
    for axis,label in zip(ax[:,0],('Missing reference fraction','Median absolute depth','Median signed normal error (°)')):
        axis.set_ylabel(label)
    ax[0,-1].legend(frameon=False,fontsize=7)
    fig.savefig(out/'geometry-region-trajectories.pdf')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    report(args.batch,args.output)
