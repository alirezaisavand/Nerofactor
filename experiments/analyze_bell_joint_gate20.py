"""File-only verification and analysis of matched Ambient and D2 joint recovery."""
import numpy as np

from benchmarks import bell_joint_gate20 as m
from experiments import analyze_bell_tensor_gate16 as metric
from experiments import bell_joint_held_gate20 as held
from experiments.analyze_bell_material_geometry_gate13 import distribution, summarize
from experiments.bell_illumination_reference_gate15 import reference_view
from experiments.bell_tensor_gate16_v2 import reference_map
from experiments.cat_confirmation_gate18_v5 import verify_witness
from infrastructure.bell_orientation_replay_gate13 import OrientationReplay
from benchmarks.neural_observation_e16 import compatibility

METHODS=(m.KNOWN,*m.ARMS)
CONTRASTS={f'{a}/{name}':(f'{a}/{light}',ref)
           for a in m.ARMS for name,light,ref in (
               ('estimated_vs_L1_truth','estimated','true/L1'),
               ('L1_vs_L1_truth','L1','true/L1'),
               ('third_vs_third_truth','third','true/third'),
               ('estimated_vs_true_L1_same_material','estimated',f'{a}/L1'))}
CONTRASTS.update({f'{m.KNOWN}/{light}':(f'{m.KNOWN}/{light}',f'true/{light}') for light in ('L1','third')})


def light_metrics(z):
    directions,light,truth=(z[key] for key in ('directions','linear_RGB','known_linear_RGB'))
    m.require(directions.shape==light.shape==truth.shape==(128,256,3)
              and directions.dtype==truth.dtype==np.float64 and light.dtype==np.float32
              and np.isfinite(light).all() and (light>=0).all() and light.max()<=np.exp(20)+32,
              'Invalid raw Gate 20 light map')
    y,x=np.mgrid[:128,:256]
    theta=(y+.5)/128*np.pi;phi=(x+.5)/256*2*np.pi
    fixed=np.stack([np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),np.cos(theta)],-1)
    # Recompute the analytic expectation from the actual saved FP32-rounded
    # directions. The fixed-grid check is only for the integration metric.
    np.testing.assert_allclose(directions,fixed,rtol=0,atol=2e-15)
    np.testing.assert_array_equal(truth,reference_map(directions,m.g15.LIGHTS['L1']))
    # Exact lat-long cell areas, normalized to sum to one. In this regular grid
    # this is proportional to sin(theta), the published midpoint weighting.
    edge=np.arange(129)*np.pi/128
    weights=((np.cos(edge[:-1])-np.cos(edge[1:]))/512)[:,None,None]
    a=light.astype(np.float64)
    a2=float((weights*a*a).sum())
    b2=float((weights*truth*truth).sum())
    m.require(a2>0 and b2>0,'Dark or undefined illumination map')
    gain=float((weights*a*truth).sum()/a2)
    def relative(value):
        return float(np.sqrt((weights*(value-truth)**2).sum()/b2))
    mean=(weights*a).sum((0,1)); target_mean=(weights*truth).sum((0,1))
    region=[]
    for lobe in m.g15.LIGHTS['L1']['lobes']:
        angle=np.degrees(np.arccos(np.clip(directions@lobe['axis'],-1,1)))
        use=angle<np.degrees(np.arccos(2**(-1/lobe['power'])))
        local=weights[...,0]*use
        norm=local.sum()
        region.append(dict(axis=lobe['axis'],solid_angle_fraction=float(norm),
            estimated_mean_RGB=(np.sum(local[...,None]*a,axis=(0,1))/norm).tolist(),
            L1_mean_RGB=(np.sum(local[...,None]*truth,axis=(0,1))/norm).tolist()))
    return dict(relative_L2=relative(a),evaluation_only_global_gain=gain,
                gain_aligned_relative_L2=relative(gain*a),mean_RGB=mean.tolist(),
                truth_mean_RGB=target_mean.tolist(),mean_RGB_ratio=(mean/target_mean).tolist(),
                maximum_RGB=a.max((0,1)).tolist(),spherical_flux_RGB=(4*np.pi*mean).tolist(),
                lobe_half_max_regions=region)


def verify_training(f,args,p,batch,arm):
    root=batch/arm
    r=held.training_receipt(f,args,root,arm)
    _,anchors,_=m.archives(f,p)
    old=anchors[arm]
    m.require(r['initial']==old['initial'] and r['historical_arm_initial_parity_verified']
              and r['policy']==f['policy'] and r.get('representation')==f['arms'][arm]['representation'],
              'Gate 20 representation or initial state changed')
    m.require(r['effective_shader']==dict(m.g16.SHADER,illumination_mode='learned_native')
              and r['effective_lighting']=='original A directional outer_light MLP'
              and r['indirect_illumination']=='identically zero'
              and r['learned_control']==f['arms'][arm]['learned_control']
              and r['diffuse_white_in_objective'] is True
              and r['optimization_terms']==['RGB_loss','material_prior','diffuse_white_prior']
              and r['trainable_parameters']['outer_light']==m.LEARNED['active_parameters']
              and r['trainable_parameters']['inner_light']==0
              and r['elapsed_seconds']<f['resources']['inner_seconds']
              and r['resources']['host_peak_RSS']<64*1024**3
              and [x['step'] for x in r['saved_endpoints']]==m.STEPS,'Incorrect Gate 20 objective, resources or lighting')
    if arm==m.AMBIENT:
        m.require(r['paired_initial_gate']['passed'] and r['physical_tensor_admission']['passed']
                  and r['effective_regularization']=='legacy_scalar_energy_specular_white_no_surface_Q_v1',
                  'Ambient tensor compatibility differs')
    for name,identity in r['outputs'].items():
        m.check(root/name,identity)
    disk={x.relative_to(root).as_posix() for x in root.rglob('*') if x.is_file()}
    m.require(disk==set(r['outputs'])|{'progress.json','recovery.json'}
              and sorted(x.name for x in root.glob('checkpoint-*.pth'))==[f'checkpoint-{s:05d}.pth' for s in m.STEPS[1:]],
              'Gate 20 checkpoint or writer inventory changed')
    ledger=r['storage_accounting']
    recorded=sum(a['bytes'] for a in r['outputs'].values())+(root/'progress.json').stat().st_size
    limit=f['resources']['output_bytes_per_arm']
    m.require(ledger['full_reconciliations']==len(m.STEPS)+2
              and ledger['bytes_before_receipt']==recorded<=ledger['peak_observed_bytes']<limit
              and recorded+(root/'recovery.json').stat().st_size<limit,'Gate 20 owned-output accounting differs')
    tapes=('photometric-indices.u32le','sampling-tapes.jsonl')
    if arm==m.AMBIENT:
        tapes+=('gaussian-tapes.jsonl',)
    m.require(all(r['outputs'][k]==old['outputs'][k] for k in tapes)
              and r['outputs'][tapes[0]]['sha256']==f['support']['photometric_index_sha256'],
              'Gate 20 actual sampling or photometric tape differs')
    h=metric.training_history(root)
    before=metric.training_history(p['completed_g16']/m.KNOWN if arm==m.AMBIENT else p['L0'])
    m.require([x['lr'] for x in h]==[x['lr'] for x in before]
              and h[0]['parameter_displacement_L1']==0<h[1]['parameter_displacement_L1']
              and all(row['gradient_groups']['inner_light']==0 and np.isfinite(row['gradient_groups']['outer_light'])
                      for row in h) and h[1]['gradient_groups']['outer_light']>0,
              'Gate 20 learning-rate or gradient path differs')
    w=r['learned_light_witnesses']
    m.require([row['step'] for row in w]==m.STEPS and len({row['outer_sha256'] for row in w})==len(m.STEPS)
              and len({row['inner_sha256'] for row in w})==1
              and all(row['outer_adam_updates']==row['step'] and row['inner_adam_states']==0 for row in w),
              'Directional light state failed to update over the original history')
    held.endpoint_light(root,r)
    verify_witness(r['compatibility_diffuse'],f['compatibility_diffuse'])
    gate=m.numeric(root/'native-reference-gate.npz')
    pix=np.asarray(f['compatibility_diffuse']['pixels'])
    ref=reference_view(p['prior']/'references',m.gate19.view(p,58,'oracle')[0],58)
    ix=np.searchsorted(ref['pixels'],pix)
    np.testing.assert_array_equal(gate['pixel_indices'],pix)
    np.testing.assert_array_equal(ref['pixels'][ix],pix)
    np.testing.assert_array_equal(np.stack([gate['coarse'],gate['reference']]),ref['components'][:,ix,0,2])
    score=compatibility(gate['native_draws'],gate['reference'],abs(gate['reference']-gate['coarse']),
                        f['policy']['compatibility_absolute'],f['policy']['compatibility_relative'])
    m.require(score['passed'] and score['precision_adequate'] and r['native_reference_gate']['passed']
              and r['native_reference_gate']['precision_adequate'],'Gate 20 native compatibility replay failed')
    for entry in r['saved_endpoints']:
        d=root/f"step-{entry['step']:05d}"
        z=m.numeric(d/'illumination.npz')
        summary=light_metrics(z)
        expected=entry['metrics']['illumination']
        m.require(m.read(d/'metrics.json')['illumination']==expected,'Illumination metrics/receipt differ')
        np.testing.assert_allclose(expected['relative_L2'],summary['relative_L2'],rtol=2e-12,atol=1e-15)
        np.testing.assert_allclose(expected['mean_spherical'],summary['mean_RGB'],rtol=2e-12,atol=1e-15)
    return r,h


def initial_parity(roots,controls,receipts,c,view):
    name=f'step-00000/camera-{c}/materials.npz'
    pairs={m.AMBIENT:(roots[m.KNOWN],receipts[m.KNOWN]),m.D2:controls[m.D2]}
    deltas={}
    for arm,(path,r) in pairs.items():
        a=m.numeric(m.check(path/name,r['outputs'][name]))
        b=m.numeric(m.check(roots[arm]/name,receipts[arm]['outputs'][name]))
        mask=b['hit_mask']
        np.testing.assert_array_equal(np.flatnonzero(mask),view['pixel_indices'])
        keys=('hit_mask','kd','metallic','mx','my','Q_world')
        if arm==m.AMBIENT:
            keys+=('Q_tensor_direct',)
        for key in keys:
            np.testing.assert_array_equal(a[key],b[key])
        deltas[arm]=float(abs(a['linear_rgb'][mask]-b['linear_rgb'][mask]).max())
    return deltas


def plot(output,physical,lighting,v,pix,maps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from benchmarks.bell_e11 import linear_to_srgb

    fig,axes=plt.subplots(1,4,figsize=(13,3.15),constrained_layout=True)
    for arm in METHODS:
        data=[physical[str(s)][arm]['held_out'] for s in m.STEPS]
        for ax,name,key in zip(axes[:3],('Q median','Q p99','Native held RGB RMSE'),
                              ('median','p99','RGB_RMSE')):
            values=[r['Q_receiving'][key] if key!='RGB_RMSE' else r[key] for r in data]
            ax.plot(m.STEPS,values,marker='o',label=arm)
            ax.set(title=name,xlabel='Completed updates')
        axes[3].plot(m.STEPS,[lighting[str(s)][arm]['relative_L2'] for s in m.STEPS],marker='o')
    axes[3].set(title='Raw light relative L2',xlabel='Completed updates')
    axes[0].legend(fontsize=7)
    fig.savefig(output/'joint-trajectories.pdf');plt.close(fig)

    fig,axes=plt.subplots(3,4,figsize=(10,7.4),constrained_layout=True)
    for row,light in enumerate(m.LIGHTS):
        reference_light='L1' if light=='estimated' else light
        roles=[f'true/{reference_light}',f'{m.KNOWN}/{reference_light}',*(f'{arm}/{light}' for arm in m.ARMS)]
        for col,role in enumerate(roles):
            image=np.zeros((128**2,3),np.uint8)
            image[pix]=linear_to_srgb(np.minimum(v[role][1,:,2],1))
            axes[row,col].imshow(image.reshape(128,128,3))
            title=('True Oracle','Known Ambient','Joint Ambient','Joint D2')[col]
            axes[row,col].set_title(f'{title} · {reference_light if col<2 else light}',fontsize=9)
            axes[row,col].axis('off')
    fig.savefig(output/'held-three-lights.pdf');plt.close(fig)
    # The same display mapping for every map. Keep raw linear values in NPZ.
    fig,axes=plt.subplots(2,3,figsize=(10.5,4),constrained_layout=True)
    truth=maps[m.KNOWN]['known_linear_RGB']
    for col,arm in enumerate(METHODS):
        z=maps[arm]['linear_RGB']
        axes[0,col].imshow(linear_to_srgb(np.minimum(z,1.)))
        axes[0,col].set_title(arm)
        error=np.sqrt(np.mean((z-truth)**2,axis=-1))
        image=axes[1,col].imshow(error,cmap='magma',vmin=0,vmax=1)
        for ax in axes[:,col]:
            ax.axis('off')
    axes[0,0].set_ylabel('Fixed-exposure display')
    fig.colorbar(image,ax=axes[1],label='Raw directional RGB RMSE',extend='max')
    fig.savefig(output/'illumination-endpoints.pdf');plt.close(fig)



def analyze(f,args,p,batch):
    refs,anchors,old_held=m.archives(f,p)
    receipts={a:verify_training(f,args,p,batch,a)[0] for a in m.ARMS}
    native=m.gate19.archive_receipts(p)[0]
    receipts[m.KNOWN]=native[m.KNOWN]
    independent_receipt=held.verify(f,args,p,batch)
    views=m.gate19.dataset(f,p,'oracle',refs)[1]
    roots={**{a:batch/a for a in m.ARMS},m.KNOWN:p['completed_g16']/m.KNOWN}
    before={m.D2:(p['L0'],anchors[m.D2])}
    orientation=OrientationReplay()
    endpoint=metric.endpoint_reader(orientation)
    cohorts=metric.held_cohorts(views)
    coverage,rasters={},{}
    per_step={}; all_lights={}; by_camera={}; held_cohorts={}; initial={}
    pair_eligibility={}
    splits={row['camera']:row['split'] for row in f['support']['cameras']}
    for step in m.STEPS:
        groups={a:{k:[] for k in ('fitting','validation','held_out')} for a in METHODS}
        for c,d in views.items():
            if step==0:
                initial[str(c)]=initial_parity(roots,before,receipts,c,d)
            row={a:metric.material_metrics(roots[a],step,c,d,endpoint)[0] for a in METHODS}
            for boundary in ('','source_'):
                common=row[m.KNOWN][boundary+'orientation_eligible']&row[m.AMBIENT][boundary+'orientation_eligible']
                for item in row.values():
                    item[boundary+'orientation_common_eligible']=common&item[boundary+'orientation_eligible']
                    item[boundary+'orientation_common_degrees']=item['orientation_source' if boundary else 'orientation_receiving']
            for a in METHODS:
                groups[a][splits[c]].append(row[a])
            if step==10000 and c in m.HELD:
                by_camera[str(c)]={a:metric.broad_metrics(row[a]) for a in METHODS}
        per_step[str(step)]={a:{k:metric.broad_metrics(metric.concatenate(v)) for k,v in scopes.items()}
                                   for a,scopes in groups.items()}
        all_lights[str(step)]={a:light_metrics(m.numeric(root/f'step-{step:05d}'/'illumination.npz')) for a,root in roots.items()}
        if step==10000:
            z={a:metric.concatenate(groups[a]['held_out']) for a in METHODS}
            cohort_arrays={k:np.concatenate([cohorts[c][k] for c in m.HELD]) for k in cohorts[m.HELD[0]]}
            held_cohorts={a:{k:summarize(z[a],mask) for k,mask in cohort_arrays.items()} for a in METHODS}
            for left,right in ((m.KNOWN,m.AMBIENT),(m.D2,m.AMBIENT)):
                common=z[left]['orientation_eligible']&z[right]['orientation_eligible']
                pair_eligibility[f'{left}:{right}']={a:distribution(z[a]['orientation_receiving'][common]) for a in (left,right)}

    first_light=[receipts[a]['learned_light_witnesses'][0]['outer_sha256'] for a in m.ARMS]
    m.require(len(set(first_light))==1,'Fresh directional light weights differ across joint histories')
    np.testing.assert_array_equal(*(m.numeric(roots[a]/'step-00000/illumination.npz')['linear_RGB'] for a in m.ARMS))
    combined={}
    for c in m.HELD:
        d=views[c]
        pix=d['pixel_indices']
        z=m.numeric(batch/'held'/f'camera-{c}.npz')
        np.testing.assert_array_equal(z['pixels'],pix)
        v={key:z['components'][:,:,j] for j,key in enumerate(m.ROLES)}
        for light in ('L1','third'):
            old=m.gate19.archived_held(p,light,c,old_held)
            np.testing.assert_array_equal(old['pixels'],pix)
            v[f'{m.KNOWN}/{light}']=old['components'][:,:,m.g16.ROLES[light].index(m.KNOWN)]
            v[f'true/{light}']=(reference_view(refs,d,c)['components'][:,:,0] if light=='L1'
                                else old['components'][:,:,m.g16.ROLES[light].index('truth')])
        # Oracle shape is shared. Excluded foreground remains undefined.
        full=int(np.prod(d['hit_mask'].shape));foreground=int(d['hit_mask'].sum())
        _,restriction=m.gate19.view(p,c,'oracle')
        coverage[str(c)]=dict(raster=full,common=len(pix),oracle_foreground=foreground,
                              undefined_foreground=foreground-len(pix),known=full-foreground+len(pix),
                              background=full-foreground,missing_geometry=0,excess_geometry=0,
                              **{key:int(restriction[key].sum()) for key in
                                 ('distance_failure','normal_failure','facing_failure')})
        rasters[str(c)]=render_scores(v,cohorts[c],coverage[str(c)])
        for name,value in v.items():
            combined.setdefault(name,[]).append(value)
        if c==m.HELD[0]:
            example,example_pixels=v,pix
    complete={k:np.concatenate(value,axis=1) for k,value in combined.items()}
    coverage['pooled']={k:sum(row[k] for row in coverage.values()) for k in next(iter(coverage.values()))}
    rasters['pooled']=render_scores(complete,cohort_arrays,coverage['pooled'])
    compensation={a:light_interaction(complete,a) for a in m.ARMS}
    gradients={}
    for arm in METHODS:
        h=metric.training_history(roots[arm])
        gradients[arm]=dict(gradient_probes={str(r['completed_updates']):r['gradient_interactions'] for r in h
                                           if 'gradient_interactions' in r},
            photo_floor=float(metric.FLOOR),
            photo_windows=[dict(start=i+1,end=i+500,mean_above_floor=float(
                np.mean([r['RGB_loss'] for r in h[i:i+500]])-metric.FLOOR)) for i in range(0,10000,500)])
    output=batch/'analysis';output.mkdir()
    m.write(output/'summary.json',dict(status='verified_complete',primary_step=10000,physical=per_step,
        physical_by_held_camera=by_camera,held_cohorts=held_cohorts,pair_orientation=pair_eligibility,
        lighting=all_lights,independent=rasters,coverage=coverage,light_material_residual_interaction=compensation,
        initial_RGB_difference=initial,orientation_replay=orientation.report(),training=gradients,
        elapsed={a:receipts[a]['elapsed_seconds'] for a in METHODS},held_elapsed=independent_receipt['elapsed_seconds'],
        work={a:receipts[a]['counters'] for a in METHODS},held_work=independent_receipt['counters'],
        support=f['support'],directional_support_sha256=f['directional_support_sha256']))
    maps={a:m.numeric(root/'step-10000/illumination.npz') for a,root in roots.items()}
    plot(output,per_step,all_lights,example,example_pixels,maps)
    write_report(output,per_step['10000'],all_lights['10000'],rasters['pooled'],pair_eligibility,receipts)
    m.write(output/'artifact-manifest.json',dict(commit=args.commit,freeze_sha256=args.freeze_sha256,
        authorization_sha256=args.authorization_sha256,known_history=f['anchors'][m.AMBIENT],
        receipts={a:m.item(batch/a/'recovery.json') for a in m.ARMS},held_receipt=m.item(batch/'held/receipt.json'),
        outputs={p.name:m.item(p) for p in output.iterdir()}))
    m.require(sum(p.stat().st_size for p in batch.rglob('*') if p.is_file())<f['resources']['batch_output_bytes'],
              'Gate 20 total output cap')



def write_report(output,physical,lights,rendered,eligibility,receipts):
    lines=['# Gate 20 · Bell joint material and illumination recovery','',
           'All primary scores use the fixed 10,000-update endpoints and identical Oracle support. '
           'Chart-based D2 is a project recipe comparison. The matched comparison is within Final-Ambient.','',
           '| History | Held Q median / p95 / p99 | Held widths MAE, major / minor | Native held fitting-acquisition RGB RMSE | Raw light relative L2 | Seconds |',
           '| --- | --- | --- | ---: | ---: | ---: |']
    for arm in METHODS:
        x=physical[arm]['held_out']
        q=x['Q_receiving']
        width='/'.join(f"{x[f'{k}_error']['mean']:.5f}" for k in ('major','minor'))
        lines.append(f"| {arm} | {q['median']:.5f} / {q['p95']:.5f} / {q['p99']:.5f} | {width} | "
                     f"{x['RGB_RMSE']:.6f} | {lights[arm]['relative_L2']:.6f} | {receipts[arm]['elapsed_seconds']:.1f} |")
    lines+=['','## Independent held rendering','',
            '| Contrast | RGB RMSE | Diffuse RMSE | Specular RMSE |','| --- | ---: | ---: | ---: |']
    for label,row in rendered.items():
        errors=[row['cohorts']['all'][k]['rmse'] for k in ('RGB','diffuse','specular')]
        lines.append(f'| {label} | {errors[0]:.6f} | {errors[1]:.6f} | {errors[2]:.6f} |')
    lines+=['','## Pairwise orientation on common eligible rows','',
            '| Pair | Eligible | Median angles | p95 angles |','| --- | ---: | --- | --- |']
    for label,row in eligibility.items():
        a,b=row.values()
        stats=lambda key: ' / '.join('undefined' if key not in x else f"{x[key]:.3f}°" for x in (a,b))
        lines.append(f"| {label} | {a['count']} | {stats('median')} | {stats('p95')} |")
    lines+=['','The estimated-light and true-L1 columns use the same material exports. The reserved third light is unseen. '
            'All image comparisons retain the original exposure. Global gain alignment is recorded only as a light-map diagnostic. '
            'The summary preserves full known support, undefined rows, error tails, grid contrasts, gradient diagnostics and timing.','',
            '[Numerical summary](summary.json) · [Recovery trajectories](joint-trajectories.pdf) · '
            '[Held renders](held-three-lights.pdf) · [Light maps](illumination-endpoints.pdf)','']
    with (output/'RESULTS.md').open('x') as stream:
        stream.write('\n'.join(lines))


def render_scores(values,cohorts,coverage):
    result={}
    for name,(pred,ref) in CONTRASTS.items():
        rows={k:metric.rgb_metrics(values[ref],values[pred],keep) for k,keep in cohorts.items()}
        line=rows['all']
        line['RGB']['diffuse_specular_cross_term']=line['RGB']['rmse']**2-line['diffuse']['rmse']**2-line['specular']['rmse']**2
        result[name]=dict(cohorts=rows,known_raster_RMSE={k:v['rmse']*np.sqrt(v['count']/coverage['known'])
                for k,v in line.items()},known_raster_count=coverage['known'],
                full_raster_defined=coverage['known']==coverage['raster'])
    return result


def light_interaction(values,arm):
    true=values['true/L1'][1,:,2]
    frozen=values[f'{arm}/L1'][1,:,2]
    estimated=values[f'{arm}/estimated'][1,:,2]
    material=frozen-true
    light=estimated-frozen
    joint=estimated-true
    return dict(count=len(true),material_mse=float(np.mean(material**2)),
                light_change_mse=float(np.mean(light**2)),cross_term=float(2*np.mean(material*light)),
                joint_mse=float(np.mean(joint**2)),lower_local_error_under_estimated=int(
                    (np.mean(joint**2,axis=1)<np.mean(material**2,axis=1)).sum()))
