"""Verify the intervention ledger and compare to saved Ambient observations."""
import numpy as np

from benchmarks import bell_information_gate17 as m
from benchmarks.donut_recovery_v1 import numeric
from experiments import analyze_bell_tensor_gate16 as metrics
from experiments import bell_tensor_gate16_v2 as g16
from infrastructure.bell_orientation_replay_gate13 import OrientationReplay

STREAMS=('photometric-indices.u32le','sampling-tapes.jsonl','gaussian-tapes.jsonl')


def verify_information(root,receipt,f):
    import torch
    from scientific_variants.bell_information_preconditioner_gate17 import information

    summary=m.read(root/'information.json')
    p,work=f['information_policy'],f['information_work']
    m.require(all(summary[k]==v for k,v in receipt['information'].items())
              and summary['policy']==p and summary['work']==work,'Information receipt differs')
    rows=summary['covered_exposures']
    calls=summary['applied_batches']
    m.require(0<calls<=work['correction_batches_max'] and 0<summary['taper_sum']<=rows<=512*calls
              and summary['additional_cotangent_reverse_sweeps']==2*calls
              and summary['preconditioned_batches_exposures']==512*work['correction_batches_max']
              and [x['completed_updates_before'] for x in summary['refreshes']]==p['refresh_steps'],
              'Information work or coverage differs')
    measurements=[summary['setup_seconds'],*summary['sampled_cotangent_seconds'],
                  *[x['seconds'] for x in summary['refreshes']]]
    m.require(len(summary['sampled_cotangent_seconds'])==work['refreshes']
              and np.isfinite(measurements).all() and min(measurements)>=0,'Invalid overhead samples')
    probes=m.read(m.ROOT/m.PROBES)['clusters']
    counts=np.asarray(summary['visible_directions_by_observation'])
    width=p['observations_per_cluster']
    m.require(counts.shape==(len(probes),width) and ((counts>=0)&(counts<=p['grid']**2)).all(),
              'Invalid incident visibility witness')
    for refresh in summary['refreshes']:
        step=refresh['completed_updates_before']
        a=numeric(root/f'information-{step:05d}.npz')
        m.require(a['jacobians'].shape==(len(probes),width,3,7)
                  and a['residuals'].shape==(len(probes),width,3)
                  and a['coordinates'].shape==(len(probes),width,7)
                  and a['adjustment'].shape==(len(probes),3,3)
                  and all(x.dtype==np.float64 and np.isfinite(x).all() for x in a.values())
                  and len(refresh['probes'])==len(probes),'Malformed numerical information capture')
        for i,(probe,row) in enumerate(zip(probes,refresh['probes'])):
            m.require(row['index']==i and row['views']==len(probe['rows']),'Unexpected information cohort')
            adjustment, expected=information(torch.from_numpy(a['jacobians'][i]),torch.from_numpy(a['residuals'][i]),p)
            np.testing.assert_allclose(adjustment.numpy(),a['adjustment'][i],atol=2e-11,rtol=1e-8)
            for key in expected:
                np.testing.assert_allclose(row[key],expected[key],atol=2e-11,rtol=1e-8)
    return summary


def verify_training(f,args,p,batch):
    from experiments.bell_information_gate17 import bind

    r,h=bind(g16.verify_training())(f,args,p,batch,m.ARM)
    saved,_,_=m.control(f,p)
    control=p['gate16']/m.CONTROL
    for key in (*STREAMS,'initial.json','paired-initial-gate.npz','physical-tensor-admission.npz','native-reference-gate.npz'):
        m.check(control/key,saved['outputs'][key])
    for name in STREAMS:
        m.require(r['outputs'][name]==saved['outputs'][name],'Gate 16 and Gate 17 update streams differ')
    from benchmarks.donut_representation_gate5_v1 import compare_capture
    for kind,name in (('paired','paired-initial-gate.npz'),('physical','physical-tensor-admission.npz'),
                      ('native','native-reference-gate.npz')):
        compare_capture(kind,numeric(batch/m.ARM/name),numeric(control/name))
    old=metrics.training_history(m.check(control/'training.jsonl',saved['outputs']['training.jsonl']).parent)
    m.require(r['initial']==saved['initial'] and [x['lr'] for x in h]==[x['lr'] for x in old],
              'Archived Ambient initialization or optimizer schedule differs')
    first=f['information_policy']['refresh_steps'][0]
    np.testing.assert_allclose([x['RGB_loss'] for x in h[:first]], [x['RGB_loss'] for x in old[:first]],
                               rtol=0,atol=2e-6)
    return r,h,old,verify_information(batch/m.ARM,r,f)


def analyze(f,args,p,batch):
    r,h,old,information=verify_training(f,args,p,batch)
    refs,_,_=m.archives(f,p)
    saved,archived_held,archived_summary=m.control(f,p)
    _,data=m.g15.parent.dataset(f,p,'oracle')
    m.directional_data(data,refs)
    cohorts=metrics.held_cohorts(data)
    probes=m.read(m.ROOT/m.PROBES)['clusters']
    centers=np.array([c['positions'][0] for c in probes])
    normals=np.array([c['normals'][0] for c in probes])
    for c in m.HELD:
        view=data[c]
        compatible=view['normals']@normals.T>=m.POLICY['normal_cosine_min']
        distance=((view['position'][:,None]-centers)**2).sum(-1)
        near=(compatible&(distance<m.POLICY['radius']**2)).any(1)
        cohorts[c].update(inside_probe_neighborhood=near,outside_probe_neighborhood=~near)
    split=m.g15.parent.split()
    control=p['gate16']/m.CONTROL
    replay=OrientationReplay()
    endpoint=metrics.endpoint_reader(replay)
    histories={}
    final_cohorts={}
    final_views={}
    for step in m.STEPS:
        groups={arm:{k:[] for k in ('fitting','validation','held')} for arm in (m.ARM,m.CONTROL)}
        for c,d in data.items():
            scope='fitting' if str(c) in split['train'] else 'held' if c in m.HELD else 'validation'
            current,maps=metrics.material_metrics(batch/m.ARM,step,c,d,endpoint)
            if step==0 or scope=='held':
                name=f'step-{step:05d}/camera-{c}/materials.npz'
                m.check(control/name,saved['outputs'][name])
                if scope=='held':
                    errors=f'step-{step:05d}/camera-{c}-errors.npz'
                    m.check(control/errors,saved['outputs'][errors])
                    previous,original=metrics.material_metrics(control,step,c,d,endpoint)
                else:
                    original=numeric(control/name)
                if step==0:
                    mask=maps['hit_mask']
                    np.testing.assert_array_equal(mask,original['hit_mask'])
                    for key,tol in (('kd',0),('metallic',0),('Q_tensor_direct',m.pair.d9.REPRESENTATION['initial_Q_atol']),
                                    ('linear_rgb',m.pair.d9.REPRESENTATION['initial_RGB_atol'])):
                        np.testing.assert_allclose(maps[key][mask],original[key][mask],rtol=0,atol=tol)
            if scope=='held':
                common=current['orientation_eligible']&previous['orientation_eligible']
                for a,val in ((m.ARM,current),(m.CONTROL,previous)):
                    val.update(orientation_common_eligible=common,orientation_common_degrees=val['orientation_receiving'])
                    groups[a][scope].append(val)
                    if step==10000:
                        final_views.setdefault(str(c),{})[a]=metrics.broad_metrics(val)
            else:
                groups[m.ARM][scope].append(current)
        histories[str(step)]={a:{k:metrics.broad_metrics(metrics.concatenate(v)) for k,v in rows.items() if v}
                              for a,rows in groups.items()}
        histories[str(step)][m.CONTROL].update({k:archived_summary['matched_pair'][str(step)][m.CONTROL][k]
                                                for k in ('fitting','validation')})
        if step==10000:
            for a,rows in groups.items():
                vals=metrics.concatenate(rows['held'])
                final_cohorts[a]={name:metrics.physical.summarize(vals,np.concatenate([cohorts[c][name] for c in m.HELD]))
                                  for name in cohorts[m.HELD[0]]}

    rendering={}
    new_held=m.read(batch/'held/receipt.json')
    for light in m.ROLES:
        truth,pred,ctrl=[],[],[]
        per_camera={}
        for c in m.HELD:
            d=data[c]
            name=f'{light}-camera-{c}.npz'
            a=numeric(m.check(batch/'held'/name,new_held['outputs'][name]))
            b=numeric(m.check(p['gate16']/'held'/name,archived_held['outputs'][name]))
            np.testing.assert_array_equal(a['pixels'],b['pixels'])
            np.testing.assert_array_equal(a['pixels'],d['pixel_indices'])
            roles=m.g16.ROLES[light]
            y=(metrics.reference_view(refs,d,c)['components'][:,:,0] if light=='L1'
               else b['components'][:,:,roles.index('truth')])
            z=a['components'][:,:,0]
            baseline=b['components'][:,:,roles.index(m.CONTROL)]
            truth.append(y); pred.append(z); ctrl.append(baseline)
            per_camera[str(c)]={arm:metrics.rgb_metrics(y,v,cohorts[c]['all']) for arm,v in ((m.ARM,z),(m.CONTROL,baseline))}
        y,z,baseline=(np.concatenate(x,axis=1) for x in (truth,pred,ctrl))
        masks={name:np.concatenate([cohorts[c][name] for c in m.HELD]) for name in cohorts[m.HELD[0]]}
        rendering[light]=dict(by_camera=per_camera,pooled={arm:{name:metrics.rgb_metrics(y,v,mask)
                                      for name,mask in masks.items()} for arm,v in ((m.ARM,z),(m.CONTROL,baseline))})

    out=batch/'analysis'
    out.mkdir()
    summary=dict(status='verified_complete',protocol=m.PROTOCOL,primary_step=10000,support=f['support'],
                 matched_pair=histories,held_physical_cohorts=final_cohorts,held_physical_by_camera=final_views,
                 independent_rendering=rendering,orientation_replay=replay.report(),information=information,
                 held_undefined_foreground=archived_summary['held_undefined_foreground'],
                 elapsed_seconds={m.ARM:r['elapsed_seconds'],m.CONTROL:saved['elapsed_seconds'],
                                  'held':new_held['elapsed_seconds']},
                 above_floor_loss={name:float(np.mean([x['RGB_loss']-metrics.FLOOR for x in tape[-100:]]))
                                   for name,tape in ((m.ARM,h),(m.CONTROL,old))})
    m.write(out/'summary.json',summary)
    figures(out,summary,{m.CONTROL:old,m.ARM:h})
    base=m.read(batch/'authorization.json')
    m.write(out/'artifact-manifest.json',dict(commit=args.commit,freeze_sha256=args.freeze_sha256,
            authorization_sha256=args.authorization_sha256,archived_control=base['Gate16_control'],
            native=m.item(batch/m.ARM/'recovery.json'),held=m.item(batch/'held/receipt.json'),
            outputs={x.name:m.item(x) for x in sorted(out.iterdir())}))
    m.require(sum(x.stat().st_size for x in batch.rglob('*') if x.is_file())<f['resources']['batch_output_bytes'],
              'Gate 17 whole output cap reached')


def figures(out,summary,histories):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(1,3,figsize=(10.5,3.2),layout='constrained')
    for arm,h in histories.items():
        chunks=np.array_split([x['RGB_loss']-metrics.FLOOR for x in h],50)
        axes[0].plot(np.arange(200,10001,200),[c.mean() for c in chunks],label=arm)
        for ax,key in zip(axes[1:],('p95','p99')):
            ax.plot(m.STEPS,[summary['matched_pair'][str(s)][arm]['held']['Q_receiving'][key]
                             for s in m.STEPS],marker='o',label=arm)
    for ax,title in zip(axes,('Fitting loss above floor','Held relative Q p95','Held relative Q p99')):
        ax.set(title=title,xlabel='Completed updates');ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.savefig(out/'trajectories.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.5,2.7),layout='constrained')
    for ax,(light,results) in zip(axes,summary['independent_rendering'].items()):
        arms=(m.CONTROL,m.ARM)
        ax.barh(arms,[results['pooled'][a]['all']['RGB']['rmse'] for a in arms])
        ax.set(title='L1 held-view' if light=='L1' else 'Unseen illumination',xlabel='Linear RGB RMSE')
    fig.savefig(out/'held-lights.pdf');plt.close(fig)
