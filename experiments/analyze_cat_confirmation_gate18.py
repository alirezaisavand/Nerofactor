"""Saved-data Cat admission, phase verification and matched analysis."""
from pathlib import Path
from hashlib import sha256

import numpy as np

from benchmarks import cat_confirmation_gate18 as m
from benchmarks.bell_e11 import verify_labels
from benchmarks.bell_known_l2_v1 import route_plan,verify_routes
from benchmarks.donut_heterogeneous_metrics_v1 import fitting_support
from benchmarks.donut_heterogeneous_training_v1 import gap
from benchmarks.donut_recovery_v1 import numeric
from benchmarks.neural_observation_e16 import compatibility
from experiments import analyze_bell_tensor_gate16 as metrics
from experiments.bell_illumination_reference_gate15 import verified_phase
from experiments.bell_tensor_gate16_v2 import verify_illumination
from experiments.cat_confirmation_render_gate18 import geometry_checks,solve,source_mask
from infrastructure.bell_material_initial_gate13_v2 import valid_record
from infrastructure.bell_orientation_replay_gate13 import OrientationReplay


def verify_render(f,args,p,batch,is_ref):
    phase='reference' if is_ref else 'held'
    root=verified_phase(f,args,phase,batch/phase)
    r=m.read(root/'receipt.json')
    resources=f['resources']
    m.require(r['protocol']==m.PROTOCOL and r['quadrature_controls']['status']=='pass'
              and r['elapsed_seconds']<resources['reference_inner_seconds' if is_ref else 'held_inner_seconds']
              and r['host_peak_RSS']<64*1024**3 and r['checkpoint_loads']==r['optimizer_returns']==0,
              'Cat rendering identity or resources differ')
    if is_ref:
        inv=m.ensure_inputs(f,p)
        v,_=m.geometry(f,p['mesh'])
        bounds=np.stack((v.min(0),v.max(0))).astype(float)
        cal=numeric(root/'calibration.npz')
        np.testing.assert_array_equal(cal['camera'],m.PANEL)
        m.require(r['camera_numeric_decodes']==len(m.PANEL) and sum(w['cpu_hit'] for row in r['geometry'].values()
                  for w in row['cpu_witnesses'])>=16,'Cat camera or witness ledger differs')
        consumed={'calibration.npz'}
        data=m.dataset(root)
    else:
        consumed=set()
        data=m.dataset(batch/'reference')
    roles={'L1':('truth',)} if is_ref else m.ROLES
    cameras=m.PANEL if is_ref else m.HELD
    for light,fields in roles.items():
        total=obs=0
        m.require(set(r['views'][light])==set(map(str,cameras)),'Unscored Cat camera')
        for i,c in enumerate(cameras):
            view=data[c]
            pix=view['pixel_indices']
            obs+=len(pix)

            def fetch(ids,grid,kind):
                key=f'{light}-{c}-{kind}-{grid}.npz'
                consumed.add(key)
                z=numeric(root/key)
                if not is_ref and kind=='base':
                    old=numeric(batch/'reference'/f'L1-{c}-base-{grid}.npz')
                    np.testing.assert_array_equal(z['visibility'],old['visibility'])
                return z

            limit=m.REFERENCE_REFINE if is_ref else m.HELD_REFINE
            state,changed,gates=solve(pix,fetch,fields,total,limit)
            row=r['views'][light][str(c)]
            m.require(row['refined_pixels']==changed and row['points']==len(pix),'Cat refinement replay differs')
            for arm,comps in gates.items():
                for name,gate in comps.items():
                    old=row['convergence'][arm][name]
                    m.require(gate['passed'] and old['passed'],'Cat component convergence failed')
                    for key in ('maximum_rgb_difference','relative_l2'):
                        np.testing.assert_allclose(gate[key],old[key],atol=2e-12,rtol=0)
            key=f'view-{c}.npz' if is_ref else f'{light}-camera-{c}.npz'
            z=numeric(root/key)
            consumed.add(key)
            for name,values in state.items():
                np.testing.assert_array_equal(z[name],values)
            if is_ref:
                name=f'rays-{c}.npz'
                ray=numeric(root/name)
                consumed.add(name)
                np.testing.assert_array_equal(ray['historical_mask'],source_mask(c,p))
                geo=geometry_checks(c,ray,cal['pose'][i],cal['K'][i],ray['historical_mask'],
                                    inv['selected'][str(c)]['maximum_hits_under_IoU'])
                for key,value in geo.items():
                    np.testing.assert_allclose(value,r['geometry'][str(c)][key],atol=2e-12,rtol=0)
                np.testing.assert_array_equal(np.flatnonzero(ray['hit']),pix)
                np.testing.assert_array_equal(z['position'],ray['positions'][pix])
                np.testing.assert_allclose(z['normals'],ray['normals'][pix],atol=2e-6,rtol=0)
                np.testing.assert_allclose(z['outgoing'],-ray['directions'][pix],atol=2e-6,rtol=0)
                check=dict(z,theta_major=np.where(z['orientation_defined'],z['theta_major'],np.nan))
                verify_labels(z['position'],z['normals'],bounds,check)
                np.testing.assert_array_equal(z['orientation_eligible'],z['orientation_defined']&
                                               (gap(z['widths_major_minor'])>=.1))
            total+=len(changed)
        work=m.g16.g15.angular_work(obs,total,len(fields))
        if is_ref:
            work.update(primary_rays=m.SIZE**2*len(m.PANEL),cpu_ray_checks_max=8*len(m.PANEL),maximum_reference_points=obs)
        m.require(work==r['counters'][light],'Cat integration work replay differs')
    m.require(consumed==set(r['outputs']),'Unverified Cat numeric artifact')
    return r,data


def reference_admission(f,args,p,batch):
    from benchmarks.bell_dense_known_l2_v1 import index_hash

    r,data=verify_render(f,args,p,batch,True)
    counts=[len(data[c]['pixel_indices']) for c in m.PANEL]
    fitting=sum(len(data[c]['pixel_indices']) for c in m.SPLITS['fitting'])
    h=sha256()
    for c,d in data.items():
        h.update(np.asarray([c,len(d['pixel_indices'])],dtype='<u4').tobytes())
        h.update(d['pixel_indices'].astype('<u4').tobytes())
        h.update(d['linear_components'][:,2].astype('<f8').tobytes())
        h.update(d['outgoing'].astype('<f8').tobytes())
    support=dict(view_counts=counts,fitting_observations=fitting,evaluation_observations=sum(counts),
                 fitting_exposures=f['training_exposures_per_arm'],photometric_index_sha256=index_hash(fitting),
                 observations_and_targets_sha256=h.hexdigest(),splits=m.SPLITS,
                 restriction='Closest Cat mesh hits, positive facing, verified raster; no historical RGB supervision')
    m.write(batch/'reference-verification.json',dict(status='verified_conditional_reference',protocol=m.PROTOCOL,
              commit=args.commit,freeze_sha256=args.freeze_sha256,authorization_sha256=args.authorization_sha256,
              reference_receipt=m.item(batch/'reference/receipt.json'),support=support,zero_native_models=True))


def admitted_reference(f,args,root,verification):
    m.require(m.digest(verification)==args.reference_verification_sha256,'Foreign Cat reference verification hash')
    a=m.read(verification)
    m.require(a['status']=='verified_conditional_reference' and a['protocol']==m.PROTOCOL
              and a['commit']==args.commit and a['authorization_sha256']==args.authorization_sha256
              and a['freeze_sha256']==args.freeze_sha256 and a['support']['splits']==f['splits']
              and a['zero_native_models'] and len(a['support']['view_counts'])==len(m.PANEL), 'Cat reference not admitted')
    r=m.read(m.check(root/'receipt.json',a['reference_receipt']))
    m.require(r['status']=='complete' and r['cleanup_verified'] and r['backend']==f['backend']
              and r['protocol']==m.PROTOCOL and r['phase']=='reference' and r['commit']==args.commit
              and r['freeze_sha256']==args.freeze_sha256 and r['authorization_sha256']==args.authorization_sha256
              and r['optimizer_returns']==r['checkpoint_loads']==0,'Cat reference receipt incomplete')
    for i,c in enumerate(m.PANEL):
        m.check(root/f'view-{c}.npz',r['outputs'][f'view-{c}.npz'])
        m.require(r['views']['L1'][str(c)]['points']==a['support']['view_counts'][i],'Cat support/receipt mismatch')
    m.require(r['counters']['L1']['maximum_reference_points']==sum(a['support']['view_counts']),'Cat count differs')
    return a


def verify_training(f,args,p,batch,arm,verification):
    root=batch/arm
    r=m.read(root/'recovery.json')
    work=m.support_work(verification['support']['view_counts'],arm)
    tensor=arm in m.TENSOR
    m.require(r['status']=='complete' and r['scientific_work_complete'] and r['cleanup_verified']
              and r['optimizer_returns']==10000 and r['counters']==work and r['backend']==f['backend']
              and r['protocol']==m.PROTOCOL and r['arm']==arm and r['commit']==args.commit
              and r['freeze_sha256']==args.freeze_sha256 and r['authorization_sha256']==args.authorization_sha256
              and r['benchmark_sha256']==verification['reference_receipt']['sha256']
              and r['reference_verification_sha256']==args.reference_verification_sha256 and r['synthetic_oracle']
              and r['matched_support']==verification['support'] and r['effective_shader']==f['active_shader']
              and r['policy']==f['policy'] and r['historical_arm_initial_parity_verified']
              and r['elapsed_seconds']<f['resources']['inner_seconds'] and r['resources']['host_peak_RSS']<64*1024**3
              and r['storage_accounting']['peak_observed_bytes']<f['resources']['output_bytes_per_arm']
              and [x['step'] for x in r['saved_endpoints']]==m.STEPS,'Cat completed training identity differs')
    for name,identity in r['outputs'].items():
        m.check(root/name,identity)
    actual={x.relative_to(root).as_posix() for x in root.rglob('*') if x.is_file()}
    m.require(actual==set(r['outputs'])|{'progress.json','recovery.json'}
              and sorted(x.name for x in root.glob('checkpoint-*.pth'))==[f'checkpoint-{s:05d}.pth' for s in m.STEPS[1:]]
              and m.digest(root/'photometric-indices.u32le')==verification['support']['photometric_index_sha256'],
              'Cat output/checkpoint/photometric inventory differs')
    if tensor:
        m.require(r['paired_initial_gate']['passed'] and r['physical_tensor_admission']['passed']
                  and r['initial']==m.read(p[arm]) and r['representation']==m.g16.pair.d9.REPRESENTATION
                  and len((root/'gaussian-tapes.jsonl').read_text().splitlines())==10000,'Cat tensor admission differs')
    else:
        valid_record(r['initial'],m.read(p[m.K1]))
    tape=metrics.training_history(root)
    audit=r['known_lighting_audit']
    verify_routes(audit['routes'],route_plan(work,tensor))
    m.require(audit['learned_module_calls']==0 and [x['step'] for x in audit['checkpoints']]==m.STEPS
              and len({x['state_sha256'] for x in audit['checkpoints']})==1
              and all(x['optimizer_light_parameters']==x['optimizer_light_states']==x['learned_light_gradients']==0
                      for x in audit['checkpoints']) and len((root/'sampling-tapes.jsonl').read_text().splitlines())==10000
              and all(x['gradient_groups']['outer_light']==x['gradient_groups']['inner_light']==0
                      and np.isfinite([x[k] for k in ('lr','RGB_loss','material_prior','diffuse_white_prior','preclip_gradient_l2')]).all()
                      for x in tape) and tape[0]['parameter_displacement_L1']==0<tape[1]['parameter_displacement_L1'],
              'Cat illumination or optimization ledger differs')
    gate=numeric(root/'native-reference-gate.npz')
    cat=numeric(batch/f'reference/view-{m.SPLITS["validation"][0]}.npz')
    ix=np.linspace(0,len(cat['pixel_indices'])-1,24).astype(int)
    np.testing.assert_array_equal(gate['pixel_indices'],cat['pixel_indices'][ix])
    np.testing.assert_array_equal(np.stack([gate['coarse'],gate['reference']]),cat['components'][:,ix,0,2])
    replay=compatibility(gate['native_draws'],gate['reference'],abs(gate['reference']-gate['coarse']),
                         f['policy']['compatibility_absolute'],f['policy']['compatibility_relative'])
    m.require(replay['passed'] and r['native_reference_gate']['passed'],'Cat native reference replay differs')
    verify_illumination(root,r)
    return r,tape


def pair_check(receipts,batch):
    a,b=m.TENSOR
    lhs,rhs=receipts[a][0],receipts[b][0]
    for key in ('photometric-indices.u32le','sampling-tapes.jsonl','gaussian-tapes.jsonl'):
        m.require(lhs['outputs'][key]==rhs['outputs'][key],'Cat Final pair tapes differ')
    m.require(all([r['lr'] for r in history]==[r['lr'] for r in receipts[a][1]] for _,history in receipts.values()),
              'Cat scheduler differs')
    from benchmarks.donut_representation_gate5_v1 import compare_capture
    for mode,name in (('paired','paired-initial-gate.npz'),('physical','tensor-physical-admission.npz'),
                      ('native','native-reference-gate.npz')):
        compare_capture(mode,numeric(batch/a/name),numeric(batch/b/name))


def cohorts(data):
    for d in data.values():
        luma=d['linear_components'][:,1]@metrics.LUMA
        d['highlight_mask']=luma>=np.quantile(luma,.9)
    results={}
    for c in m.HELD:
        d=data[c]
        nearby,bright=fitting_support(data,c,fitting_cameras=m.SPLITS['fitting'])
        results[c]=dict(all=np.ones(len(nearby),bool),no_fitting_view=nearby==0,one_fitting_view=nearby==1,
                        multiple_fitting_views=nearby>=2,no_nearby_highlight=bright==0,own_highlight=d['highlight_mask'],
                        near_isotropic=gap(d['widths_major_minor'])<.1,
                        grazing=(d['normals']*d['outgoing']).sum(1)<.1)
    return results


def held_scores(batch,data,groups):
    def score(truth,pred,keep):
        values=metrics.rgb_metrics(truth,pred,keep)
        if keep.any():
            values['RGB']['diffuse_specular_residual_cross_term']=(values['RGB']['rmse']**2
                -values['diffuse']['rmse']**2-values['specular']['rmse']**2)
        return values

    result={}
    for light,roles in m.ROLES.items():
        all_truth=[]
        all_values={arm:[] for arm in m.ARMS}
        cameras={}
        for c in m.HELD:
            target=data[c]
            z=numeric(batch/'held'/f'{light}-camera-{c}.npz')
            np.testing.assert_array_equal(z['pixels'],target['pixel_indices'])
            truth=(z['components'][:,:,roles.index('truth')] if light=='third' else
                   np.stack((target['coarse_components'],target['linear_components'])))
            all_truth.append(truth)
            cameras[str(c)]={}
            for arm in m.ARMS:
                pred=z['components'][:,:,roles.index(arm)]
                all_values[arm].append(pred)
                cameras[str(c)][arm]=score(truth,pred,groups[c]['all'])
        truth=np.concatenate(all_truth,axis=1)
        masks={k:np.concatenate([groups[c][k] for c in m.HELD]) for k in groups[m.HELD[0]]}
        pooled={a:{k:score(truth,np.concatenate(pred,axis=1),mask) for k,mask in masks.items()}
                for a,pred in all_values.items()}
        size=len(m.HELD)*m.SIZE**2
        full={a:{comp:v['rmse']*np.sqrt(v['count']/size) for comp,v in fields['all'].items()}
              for a,fields in pooled.items()}
        result[light]=dict(by_camera=cameras,pooled=pooled,full_raster_RMSE=full,
                           full_raster_pixels=size,common_foreground=len(truth[0]),undefined_foreground=0)
    return result


def analyze(f,args,p,batch):
    verified=admitted_reference(f,args,batch/'reference',batch/'reference-verification.json')
    receipts={a:verify_training(f,args,p,batch,a,verified) for a in m.ARMS}
    pair_check(receipts,batch)
    ref,data=verify_render(f,args,p,batch,True)
    held,_=verify_render(f,args,p,batch,False)
    cohort=cohorts(data)
    replay=OrientationReplay()
    endpoint=metrics.endpoint_reader(replay)
    physical,band,cameras={}, {}, {}
    for step in m.STEPS:
        groups={a:{key:[] for key in m.SPLITS} for a in m.ARMS}
        for c,d in data.items():
            rows,maps={},{}
            for arm in m.ARMS:
                rows[arm],maps[arm]=metrics.material_metrics(batch/arm,step,c,d,endpoint)
            t,u=m.TENSOR
            if step==0:
                mask=maps[t]['hit_mask']
                for key,tol in (('kd',0),('metallic',0),('Q_tensor_direct',m.g16.pair.d9.REPRESENTATION['initial_Q_atol']),
                                ('linear_rgb',m.g16.pair.d9.REPRESENTATION['initial_RGB_atol'])):
                    np.testing.assert_allclose(maps[t][key][mask],maps[u][key][mask],atol=tol,rtol=0)
            common=rows[t]['orientation_eligible']&rows[u]['orientation_eligible']
            triple=common&rows[m.K1]['orientation_eligible']
            split=next(k for k,ids in m.SPLITS.items() if c in ids)
            if step==10000 and c in m.HELD:
                cameras[str(c)]={}
            for arm,val in rows.items():
                val.update(orientation_common_eligible=common if arm in m.TENSOR else triple,
                           orientation_common_degrees=val['orientation_receiving'])
                groups[arm][split].append(val)
                if step==10000 and c in m.HELD:
                    cameras[str(c)][arm]=metrics.broad_metrics(val)
                    cameras[str(c)][arm]['orientation_all_three_degrees']=metrics.physical.distribution(val['orientation_receiving'][triple])
        physical[str(step)]={a:{k:metrics.broad_metrics(metrics.concatenate(x)) for k,x in scopes.items()}
                             for a,scopes in groups.items()}
        for scope in m.SPLITS:
            joint=np.logical_and.reduce([metrics.concatenate(groups[a][scope])['orientation_eligible'] for a in m.ARMS])
            for arm in m.ARMS:
                angles=metrics.concatenate(groups[arm][scope])['orientation_receiving']
                physical[str(step)][arm][scope]['orientation_all_three_degrees']=metrics.physical.distribution(angles[joint])
        if step==10000:
            for arm in m.ARMS:
                vals=metrics.concatenate(groups[arm]['held_out'])
                band[arm]={key:metrics.physical.summarize(vals,np.concatenate([cohort[c][key] for c in m.HELD]))
                           for key in cohort[m.HELD[0]]}
    independent=held_scores(batch,data,cohort)
    out=batch/'analysis'
    out.mkdir()
    training={a:rows for a,(_,rows) in receipts.items()}
    summary=dict(status='verified_complete',protocol=m.PROTOCOL,primary_step=10000,
                 physical=physical,held_cohorts=band,held_physical_by_camera=cameras,independent=independent,
                 support=verified['support'],geometry=ref['geometry'],fitting_camera_angles=ref['fitting_camera_angle_degrees'],
                 orientation_replay=replay.report(),numerical_convergence={'reference':ref['views'],'held':held['views']},
                 total_elapsed={'reference':ref['elapsed_seconds'],'held':held['elapsed_seconds'],
                                **{a:r['elapsed_seconds'] for a,(r,_) in receipts.items()}},
                 training_work={a:r['counters'] for a,(r,_) in receipts.items()},
                 integration_work={'reference':ref['counters'],'held':held['counters']},
                 above_floor_loss={a:float(np.mean([x['RGB_loss']-metrics.FLOOR for x in rows[-100:]]))
                                   for a,rows in training.items()})
    artifact_path=out/'summary.json'
    m.write(artifact_path,summary)
    figures(out,summary,training)
    m.write(out/'artifact-manifest.json',dict(commit=args.commit,freeze_sha256=args.freeze_sha256,
            authorization_sha256=args.authorization_sha256,reference_verification=m.item(batch/'reference-verification.json'),
            reference=m.item(batch/'reference/receipt.json'),held=m.item(batch/'held/receipt.json'),
            native={a:m.item(batch/a/'recovery.json') for a in m.ARMS},
            outputs={x.name:m.item(x) for x in sorted(out.iterdir())}))
    m.require(sum(x.stat().st_size for x in batch.rglob('*') if x.is_file())<f['resources']['batch_output_bytes'],
              'Cat whole-batch output cap reached')


def figures(out,s,training):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(1,3,figsize=(11,3.3),constrained_layout=True)
    for arm,rows in training.items():
        chunks=np.array_split([x['RGB_loss']-metrics.FLOOR for x in rows],50)
        axes[0].plot(np.arange(200,10001,200),[c.mean() for c in chunks],label=arm)
        for ax,key in zip(axes[1:],('median','p95')):
            ax.plot(m.STEPS,[s['physical'][str(n)][arm]['held_out']['Q_receiving'][key] for n in m.STEPS],
                    marker='o',label=arm)
    for ax,title in zip(axes,('Fitting RGB loss above floor','Held Q median','Held Q p95')):
        ax.set(title=title,xlabel='Completed updates');ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.savefig(out/'trajectories.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.5,2.8),constrained_layout=True)
    for ax,(light,row) in zip(axes,s['independent'].items()):
        ax.barh(m.ARMS,[row['pooled'][arm]['all']['RGB']['rmse'] for arm in m.ARMS])
        ax.set(title='L1 held-view reconstruction' if light=='L1' else 'Unseen illumination',xlabel='Linear RGB RMSE')
    fig.savefig(out/'held-lights.pdf');plt.close(fig)
