"""Compare total-RGB and specular-only held gradients from Gate 27 captures."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import geometry_appearance_gate27 as g
from experiments.analyze_geometry_appearance_gate27 import (
    EPS, cosine, read_arrays, score_gradients, stats,
)
from experiments.geometry_appearance_gate26 import derivative


def vectors(pred,truth,h,centers):
    target=truth[:,0,None]
    p=pred.reshape(len(pred),centers,9,3)
    t=truth.reshape(p.shape)
    jp=derivative(np.moveaxis(p,2,0),h,True)
    jt=derivative(np.moveaxis(t,2,0),h,True)

    def compute(j,residual):
        return np.einsum('...ij,...i->...j',j,residual)/np.sqrt((residual**2).sum(-1)+EPS)[...,None]

    return compute(jp,p[:,:,0]-target),compute(jt,t[:,:,0]-target)


def paired_metrics(spec_pred,spec_truth,diffuse,eligible,f):
    predictions=(spec_pred+diffuse,spec_pred)
    reference=(spec_truth+diffuse,spec_truth)
    args=f['difference_step'],len(f['centers_rad'])
    curves=[vectors(p,t,*args) for p,t in zip(predictions,reference)]
    total,spec=[cosine(a,b,f['gradient_min_norm']) for a,b in curves]
    off=eligible.copy();off[:,0]=False
    both=off&np.isfinite(total)&np.isfinite(spec)
    t,s=total[both],spec[both]
    scores={label:score_gradients(p,t,eligible,f['difference_step'],f) for label,p,t in
            zip(('total','specular'),predictions,reference)}
    scores['matched']=dict(
        off_stencils=int(off.sum()),resolved_both=int(both.sum()),
        total_defined_only=int((off&np.isfinite(total)&~np.isfinite(spec)).sum()),
        specular_defined_only=int((off&np.isfinite(spec)&~np.isfinite(total)).sum()),
        unresolved_both=int((off&~np.isfinite(total)&~np.isfinite(spec)).sum()),
        total_wrong=int((t<0).sum()),specular_wrong=int((s<0).sum()),
        both_wrong=int(((t<0)&(s<0)).sum()),
        total_right_specular_wrong=int(((t>=0)&(s<0)).sum()),
        specular_right_total_wrong=int(((s>=0)&(t<0)).sum()),
        total_cosine=stats(t),specular_cosine=stats(s),specular_minus_total_cosine=stats(s-t))
    return scores


def matched_arms(predictions,eligible,truth,diffuse,f):
    off=eligible.copy()
    off[:,0]=False
    fields={}
    for arm,pred in predictions.items():
        fields[arm]={}
        for label,p,t in (('specular',pred,truth),('total',pred+diffuse,truth+diffuse)):
            a,b=vectors(p,t,f['difference_step'],len(f['centers_rad']))
            fields[arm][label]=cosine(a,b,f['gradient_min_norm'])
    comparisons={}
    for a,b in combinations(predictions,2):
        comparison={}
        for label in ('total','specular'):
            x,y=fields[a][label],fields[b][label]
            shared=off&np.isfinite(x)&np.isfinite(y)
            comparison[label]=dict(eligible=int(off.sum()),count=int(shared.sum()),
                first_wrong=int((shared&(x<0)).sum()),second_wrong=int((shared&(y<0)).sum()),
                cosine_delta=stats(y[shared]-x[shared]),
                only_first_resolved=int((off&np.isfinite(x)&~np.isfinite(y)).sum()),
                only_second_resolved=int((off&np.isfinite(y)&~np.isfinite(x)).sum()))
        comparisons[f'{b}-{a}']=comparison
    return comparisons


def azimuth_shape(f,frozen):
    luma=np.array([.2126,.7152,.0722])
    out={}
    angular=frozen['angular']
    for light in f['lights']:
        ref=angular['reference'][light]
        for key,series in angular.items():
            if not key.startswith(light+'-'):
                continue
            paired=[(a,b) for a,b in zip(series,ref) if a is not None and b is not None]
            if not paired:
                out[key]=dict(count=0)
                continue
            radiance,reference=np.array(paired).transpose(1,0,2)
            v,t=radiance@luma,reference@luma
            shift=v-v.mean()
            target=t-t.mean()
            c=cosine(shift[None],target[None],f['gradient_min_norm'])[0]
            out[key]=dict(count=len(paired),rgb_rmse=float(np.sqrt(np.mean((radiance-reference)**2))),
                          centered_luminance_cosine=float(c) if np.isfinite(c) else None,
                          fitted_range=float(np.ptp(v)),physical_range=float(np.ptp(t)))
    return out


def held_scopes(held):
    labels=held['cohort']
    anisotropic=held['fields'][:,-2]!=held['fields'][:,-1]
    scopes={name:labels==name for name in sorted(set(labels))}
    # The frozen key "all" refers to the all-held cohort, not the pooled set.
    return dict(scopes,pooled=np.ones(len(labels),dtype=bool),exact_isotropy=~anisotropic,
                anisotropic=anisotropic,orientation_anisotropic=scopes['orientation']&anisotropic)


def verify_capture(root,f):
    load=lambda p:json.loads((root/p).read_text())
    r=load('receipt.json')
    a=load('artifact-manifest.json')
    require=g.require
    require(r['status']=='complete' and (root/'host-exit-code.txt').read_text().strip()=='0',
            'Gate 27 did not complete')
    require(r['freeze_sha256']==g.digest(root/'freeze.json') and r['authorization_sha256']==g.digest(root/'authorization.json') and
            load('authorization.json')==g.authorization(f,r['commit'],r['freeze_sha256']), 'Detached Gate 27 batch')
    require(a['commit']==r['commit'] and a['freeze_sha256']==r['freeze_sha256'],'Detached Gate 27 manifest')
    require(r['histories']==len(f['histories']) and r['optimizer_updates']==f['updates']*len(f['histories']) and
            r['historical_checkpoint_loads']==r['geometry_optimizer_updates']==0 and
            len(r['cpu_affinity'])==f['runtime']['threads'] and r['wall_seconds']<=f['runtime']['tmux_watchdog_seconds'],
            'Gate 27 work plan differs')
    require(set(r['work'])==set(f['limits']) and all(0<=n<=f['limits'][k] for k,n in r['work'].items()),
            'Gate 27 work cap differs')
    for name,identity in a['files'].items():
        path=root/name
        require(not path.is_symlink() and path.stat().st_size==identity['bytes'] and
                g.digest(path)==identity['sha256'], 'Changed Gate 27 capture: '+name)
    models=load('decoders/manifest.json')
    expected={f"{v['light']}-{v['seed']}-{v['arm']}" for v in f['histories']}
    require(set(models)==expected,'Missing decoder work')
    for seed in f['seeds']:
        group=[v for v in models.values() if v['seed']==seed]
        require(len({v['initial_state_sha256'] for v in group})==len({v['photometric_tape_sha256'] for v in group})==1,
                'Different initial parameter bytes or photometric indices')
    for key,v in models.items():
        expect=f['updates']*f['batch']*(r['order']**2*4 if v['arm']=='D' else 1)
        require(v['status']=='complete' and v['optimizer_updates']==f['updates'] and v['prediction_point_evaluations']==expect and
                v['lr']==f['learning_rate'] and v['trainable_parameters']==170246,'Missing decoder completion: '+key)
    require(sum(v['prediction_point_evaluations'] for v in models.values())==r['work']['fit_decoder_points'],
            'Decoder work ledger differs')
    return r,models


def make_plots(dest,f,supp,logs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
    fig,axs=plt.subplots(1,3,figsize=(8.5,3.3),layout='constrained')
    for ax,light in zip(axs,f['lights']):
        for j,seed in enumerate(f['seeds']):
            blocks=[supp[f'{light}-{seed}-{arm}']['pooled']['matched'] for arm in ('A','B','C','D')]
            for offset,scope,color in ((-.07,'total','#13778f'),(.07,'specular','#ac512c')):
                x=np.arange(4)+offset+(.18 if j else -.18)
                y=[v[scope+'_wrong']/v['resolved_both'] if v['resolved_both'] else np.nan for v in blocks]
                ax.scatter(x,y,c=color,marker=('o','s')[j],label=f'{scope} {seed}')
        ax.set(title=light,xticks=range(4),xticklabels=('A','B','C','D'),ylabel='Wrong descent fraction',ylim=(-.04,1.04))
        ax.grid(axis='y',alpha=.18)
    axs[-1].legend(fontsize=6,frameon=False,loc='upper left')
    fig.savefig(dest/'specular-vs-total.pdf');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(8.5,3.1),layout='constrained')
    colors=dict(zip('ABCD',('#2585a7','#a65535','#2d8665','#8548a6')))
    for light,ax in zip(f['lights'],axs):
        for arm,seed in [(a,s) for a in 'ABCD' for s in f['seeds']]:
            row=logs[f'{light}-{seed}-{arm}']
            ax.plot([r['step'] for r in row],[max(r['loss'],1e-8) for r in row],color=colors[arm],
                    label=arm if seed==f['seeds'][0] else None,ls='-' if seed==f['seeds'][0] else ':',lw=1)
        ax.set(title=light,xlabel='Update',ylabel='Batch RGB loss above floor',yscale='log')
        ax.grid(alpha=.18)
    axs[-1].legend(frameon=False)
    fig.savefig(dest/'training-trajectories.pdf');plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('batch',type=Path)
    p.add_argument('destination',type=Path)
    args=p.parse_args()
    root=args.batch
    f=g.plan(g.digest(root/'freeze.json'))
    g.require(root.resolve()==Path(f['output']),'Unexpected Gate 27 batch root')
    r,models=verify_capture(root,f)
    held=read_arrays(root/'reference'/'held.npz')
    predictions=read_arrays(root/'predictions'/'held.npz')
    frozen=json.loads((root/'metrics.json').read_text())
    eligible=held['eligible']&held['eligible'][:,0:1]
    scopes=held_scopes(held)
    cohort_labels=sorted(set(held['cohort']))
    supplement={}
    pairs={}
    for light in f['lights']:
        index=list(f['lights']).index(light)
        true=held['components'][:,:,index,1]
        diffuse=held['components'][:,:,index,0]
        for key in frozen['metrics'][light]:
            pred=(held['known_light_selected_order_specular'][:,:,index] if key.endswith('-known_quadrature')
                  else predictions[key])
            row={name:paired_metrics(pred[mask],true[mask],diffuse[mask],eligible[mask],f)
                 for name,mask in scopes.items()}
            pooled=row['pooled']['total']
            for name in ('true_count','off_count','resolved','wrong_descent'):
                g.require(pooled[name]==sum(row[label]['total'][name] for label in cohort_labels),
                          'Pooled and stratified held denominators differ: '+key)
            for label in cohort_labels:
                original=frozen['metrics'][light][key][label]
                replay=row[label]['total']
                for name in ('true_count','off_count','resolved','wrong_descent'):
                    g.require(replay[name]==original[name], 'Saved total-RGB metric differs: '+key+'/'+label)
                if replay['specular_RGB_RMSE'] is not None:
                    np.testing.assert_allclose(replay['specular_RGB_RMSE'],original['specular_RGB_RMSE'],
                                               rtol=1e-12,atol=1e-15)
            supplement[key]=row
        for seed in f['seeds']:
            key=f'{light}-{seed}'
            pairs[key]=matched_arms({arm:predictions[f'{key}-{arm}'] for arm in 'ABCD'},
                                    eligible,true,diffuse,f)
    logs={key:[json.loads(s) for s in (root/'decoders'/key/'progress.jsonl').read_text().splitlines()] for key in models}
    for progress in logs.values():
        g.require([q['step'] for q in progress]==[1,*range(100,f['updates']+1,100)],'Missing decoder progress probes')
    dest=args.destination
    dest.mkdir(parents=True)
    g.write(dest/'specular-only.json',dict(protocol='gate27-file-only-specular-vs-total-v2',capture=r['commit'],
            held_rows=len(held['fields']),common_reference_stencils=int(eligible.sum()),scores=supplement,
            matched_arm_contrasts=pairs,azimuth_shape=azimuth_shape(f,frozen),
            additional_neural_queries=0,additional_physical_queries=0,optimizer_updates=0))
    g.write(dest/'training-trajectories.json',logs)
    g.write(dest/'verification.json',dict(receipt_sha256=g.digest(root/'receipt.json'),
        artifact_manifest_sha256=g.digest(root/'artifact-manifest.json'),models=len(models),
        total_cohort_replay=True,pooled_counts_verified=True,matched_support_verified=True,
        frozen_all_key='all-held cohort',supplement_pooled_key='all 144 held observations'))
    make_plots(dest,f,supplement,logs)


if __name__=='__main__':
    main()
