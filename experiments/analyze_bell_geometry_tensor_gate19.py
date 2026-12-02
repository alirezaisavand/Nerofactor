"""File-only factorial analysis with the original Bell observation masks."""
from pathlib import Path

import numpy as np

from benchmarks import bell_geometry_tensor_gate19 as m
from experiments import analyze_bell_tensor_gate16 as metrics
from experiments.analyze_bell_material_geometry_gate13 import correlation, distribution, summarize
from experiments.bell_geometry_tensor_gate19 import verify_render, verify_training
from experiments.bell_illumination_reference_gate15 import reference_view
from infrastructure.bell_orientation_replay_gate13 import OrientationReplay

CHART, AMBIENT = m.g16.ARMS
CHART_O1, AMBIENT_O1 = m.ARMS
METHODS = (*m.g16.ARMS,*m.ARMS)
ORIENTATION_PAIRS = {
    'Oracle_representation': (CHART, AMBIENT),
    'O1_representation': (CHART_O1, AMBIENT_O1),
    'Chart_geometry': (CHART, CHART_O1),
    'Ambient_geometry': (AMBIENT, AMBIENT_O1),
}
CONTRASTS = {
    'O1_true-minus-Oracle_true': ('true-O1','true-Oracle'),
    'Chart_Oracle-minus-Oracle_true': (CHART,'true-Oracle'),
    'Ambient_Oracle-minus-Oracle_true': (AMBIENT,'true-Oracle'),
    'Chart_O1-minus-O1_true': (CHART_O1,'true-O1'),
    'Ambient_O1-minus-O1_true': (AMBIENT_O1,'true-O1'),
    'Chart_O1-minus-Oracle_true': (CHART_O1,'true-Oracle'),
    'Ambient_O1-minus-Oracle_true': (AMBIENT_O1,'true-Oracle'),
    'Chart_O1-minus-Chart_Oracle': (CHART_O1,CHART),
    'Ambient_O1-minus-Ambient_Oracle': (AMBIENT_O1,AMBIENT),
    'Ambient-minus-Chart_Oracle': (AMBIENT,CHART),
    'Ambient-minus-Chart_O1': (AMBIENT_O1,CHART_O1),
}


def contrasts(values):
    return dict(Chart_O1_minus_Oracle=values[CHART_O1]-values[CHART],
                Ambient_O1_minus_Oracle=values[AMBIENT_O1]-values[AMBIENT],
                Ambient_minus_Chart_Oracle=values[AMBIENT]-values[CHART],
                Ambient_minus_Chart_O1=values[AMBIENT_O1]-values[CHART_O1],
                geometry_representation_interaction=(values[AMBIENT_O1]-values[CHART_O1])
                                                    -(values[AMBIENT]-values[CHART]))


def support(archive):
    a,b=(archive['coverage_'+key+'_hit'] for key in ('oracle','O1'))
    common=archive['coverage_positive_pool']
    m.require((~common | (a&b)).all(),'Common support includes absent geometry')
    known=common|(~a&~b)
    counts = dict(raster_pixels=len(a), common_evaluated=int(common.sum()),
                oracle_foreground=int(a.sum()), O1_foreground=int(b.sum()),
                missing_O1=int((a&~b).sum()), excess_O1=int((b&~a).sum()),
                undefined_Oracle=int((a&~common).sum()), undefined_O1=int((b&~common).sum()),
                known_Oracle=int((common|~a).sum()), known_O1=int((common|~b).sum()),
                both_background=int((~a&~b).sum()), jointly_known=int(known.sum()),
                jointly_undefined=int((~known).sum()))
    for reason in ('distance_failure','normal_failure','facing_failure'):
        key='coverage_'+reason
        if key in archive:
            counts[reason]=int(archive[key].sum())
    return counts


def independent_values(f,p,batch,c,reference,old_held,new_held,archive):
    roles=m.g16.ROLES
    result={}
    for light in m.ROLES:
        name=f'{light}-camera-{c}.npz'
        old=m.archived_held(p,light,c,old_held)
        new=m.numeric(m.check(batch/'held'/name,new_held['outputs'][name]))
        np.testing.assert_array_equal(old['pixels'],archive['pixel_indices'])
        np.testing.assert_array_equal(new['pixels'],old['pixels'])
        values={arm:old['components'][:,:,roles[light].index(arm)] for arm in m.g16.ARMS}
        values.update({arm:new['components'][:,:,i] for i,arm in enumerate(m.ROLES[light])})
        if light=='L1':
            values['true-Oracle']=reference[:,:,0]
            values['true-O1']=archive['O1_true_components_coarse_fine']
        else:
            values['true-Oracle']=old['components'][:,:,roles[light].index('truth')]
        m.require(set(values)=={'true-Oracle','true-O1',*METHODS},'Gate 19 independent role inventory differs')
        result[light]=values
    return result


def score(values, masks, counts):
    def metric(pred, target, selection):
        result=metrics.rgb_metrics(target,pred,selection)
        if selection.any():
            total=result['RGB']['rmse']**2
            components=sum(result[key]['rmse']**2 for key in ('diffuse','specular'))
            result['RGB']['diffuse_specular_residual_cross_term']=total-components
        return result

    pooled={key:{band:metric(values[pred],values[ref],mask) for band,mask in masks.items()}
            for key,(pred,ref) in CONTRASTS.items()}
    for name,(pred,ref) in CONTRASTS.items():
        same_o1=pred.endswith('O1') and ref.endswith('O1')
        same_oracle=pred in (*m.g16.ARMS,'true-Oracle') and ref in (*m.g16.ARMS,'true-Oracle')
        den=counts['known_O1' if same_o1 else 'known_Oracle' if same_oracle else 'jointly_known']
        pooled[name]['raster_known_support']={k:v['rmse']*np.sqrt(v['count']/den)
                                              for k,v in pooled[name]['all'].items()}
        pooled[name]['raster_denominator']=den
        pooled[name]['full_raster_defined']=den==counts['raster_pixels']
    within={key:pooled[key]['all']['RGB']['rmse'] for key in pooled}
    errors={arm:metric(values[arm],values['true-Oracle'],masks['all']) for arm in METHODS}
    delta={component:contrasts({a:errors[a][component]['rmse'] for a in METHODS})
           for component in ('RGB','diffuse','specular')}
    delta['within_geometry_RGB_RMSE_interaction']=(within['Ambient_O1-minus-O1_true']-within['Chart_O1-minus-O1_true']
                    -within['Ambient_Oracle-minus-Oracle_true']+within['Chart_Oracle-minus-Oracle_true'])
    return dict(contrasts=pooled, joint_error_scalar_differences=delta)


def analyze(f,args,p,batch):
    refs,*_=m.archives(f,p)
    native,old_held=m.archive_receipts(p)
    reference=verify_render(f,args,p,batch,'reference')
    held=verify_render(f,args,p,batch,'held')
    receipts={arm:verify_training(f,args,p,batch,arm) for arm in m.ARMS}
    for kind, filename in (('paired','paired-initial-gate.npz'),('native','native-reference-gate.npz'),
                           ('physical','tensor-physical-admission.npz')):
        from benchmarks.donut_representation_gate5_v1 import compare_capture
        compare_capture(kind,*(m.numeric(batch/arm/filename) for arm in m.ARMS))
    oracle=m.dataset(f,p,'oracle',refs)[1]
    o1=m.dataset(f,p,'O1',refs)[1]
    roots=dict({a:p['completed_g16']/a for a in m.g16.ARMS},**{a:batch/a for a in m.ARMS})
    cohorts=metrics.held_cohorts(oracle)
    geom={}; coverage={}; views={light:{} for light in m.ROLES}
    inventory=m.read(m.ROOT/m.g13.INVENTORY)['files']['gate12']
    for c in m.HELD:
        old=m.archived_l1_truth(p,c)
        coverage[str(c)]=support(old)
        np.testing.assert_array_equal(old['pixel_indices'],o1[c]['pixel_indices'])
        for key in ('near_open_boundary','normal_gt15','displacement_gt01','relit_highlight'):
            cohorts[c][key]=old['cohort_'+key]
        a,b=oracle[c],o1[c]
        n=np.degrees(np.arccos(np.clip((a['normals']*b['normals']).sum(1),-1,1)))
        displacement=np.linalg.norm(a['position']-b['position'],axis=1)
        name=f'{c}-O1-base-512.npz'
        vis=m.numeric(m.check(p['gate12']/name,inventory[name]))
        ix=np.searchsorted(vis['pixels'],b['pixel_indices'])
        np.testing.assert_array_equal(vis['pixels'][ix],b['pixel_indices'])
        xor=vis['visibility'][ix,2]/512**2
        cohorts[c]['incident_disagreement_any']=xor>0
        geom[c]=dict(normal_degrees=n,position_distance=displacement,incident_disagreement_fraction=xor)
        fields=independent_values(f,p,batch,c,reference_view(refs,a,c)['components'],old_held,held,old)
        for light in views:
            views[light][c]=fields[light]

    replay=OrientationReplay(); endpoint=metrics.endpoint_reader(replay)
    physical={}; by_camera={}; cohort_endpoints={}; interactions={}; associations={}; angle_pairs={}
    union={k:np.concatenate([cohorts[c][k] for c in m.HELD]) for k in cohorts[m.HELD[0]]}
    splits={r['camera']:r['split'] for r in f['support']['cameras']}
    spatial={k:np.concatenate([geom[c][k] for c in m.HELD]) for k in geom[m.HELD[0]]}
    for step in m.STEPS:
        groups={a:{s:[] for s in ('fitting','validation','held_out')} for a in METHODS}
        for c in oracle:
            vals={}; maps={}
            for a in METHODS:
                d=o1[c] if a in m.ARMS else oracle[c]
                vals[a],maps[a]=metrics.material_metrics(roots[a],step,c,d,endpoint)
            if step==0:
                mask=maps[CHART_O1]['hit_mask']
                for key,tol in (('kd',0),('metallic',0),('Q_tensor_direct',m.g16.pair.d9.REPRESENTATION['initial_Q_atol']),
                                ('linear_rgb',m.g16.pair.d9.REPRESENTATION['initial_RGB_atol'])):
                    np.testing.assert_allclose(maps[CHART_O1][key][mask],maps[AMBIENT_O1][key][mask],atol=tol,rtol=0)
            for e,key in (('orientation_eligible','orientation'),('source_orientation_eligible','source_orientation')):
                common=np.logical_and.reduce([v[e] for v in vals.values()])
                for v in vals.values():
                    v[key+'_common_eligible']=common
                    v[key+'_common_degrees']=v['orientation_receiving' if key=='orientation' else 'orientation_source']
            for a in METHODS:
                groups[a][splits[c]].append(vals[a])
            if step==10000 and c in m.HELD:
                by_camera[str(c)]={a:metrics.broad_metrics(v) for a,v in vals.items()}
        physical[str(step)]={a:{k:metrics.broad_metrics(metrics.concatenate(x)) for k,x in scopes.items()}
                             for a,scopes in groups.items()}
        if step==10000:
            held_rows={a:metrics.concatenate(groups[a]['held_out']) for a in METHODS}
            cohort_endpoints={a:{k:summarize(v,mask) for k,mask in union.items()} for a,v in held_rows.items()}
            for kind,(left,right) in ORIENTATION_PAIRS.items():
                angle_pairs[kind]={}
                for frame,eligible in (('receiving','orientation_eligible'),('source','source_orientation_eligible')):
                    common=held_rows[left][eligible]&held_rows[right][eligible]
                    angle_pairs[kind][frame]={arm:distribution(held_rows[arm]['orientation_'+frame][common])
                                              for arm in (left,right)}
            fields=('Q_receiving','Q_source','major_error','minor_error','major_bias','minor_bias',
                    'color_error','metallic_error','gap','orientation_common_degrees','source_orientation_common_degrees')
            interactions={k:contrasts({a:physical[str(step)][a]['held_out'][k]['median'] for a in METHODS})
                          for k in fields if physical[str(step)][METHODS[0]]['held_out'][k]['count']}
            for a,v in held_rows.items():
                geometry_delta=v['Q_source']-held_rows[m.CONTROLS.get(a,a)]['Q_source']
                associations[a]={k:dict(Q_source=correlation(metric,v['Q_source']),
                                        geometry_delta=correlation(metric,geometry_delta)) for k,metric in spatial.items()}
                associations[a].update({k:correlation(mask,v['Q_source']) for k,mask in union.items()})

    coverage['pooled']={k:sum(row[k] for row in coverage.values()) for k in next(iter(coverage.values()))}
    independent={}
    for light,outputs in views.items():
        combined={k:np.concatenate([outputs[c][k] for c in m.HELD],axis=1) for k in outputs[m.HELD[0]]}
        independent[light]=dict(pooled=score(combined,union,coverage['pooled']),
                               by_camera={str(c):score(outputs[c],cohorts[c],coverage[str(c)]) for c in m.HELD})
        for a in METHODS:
            joint=np.sqrt(((combined[a][1,:,2]-combined['true-Oracle'][1,:,2])**2).mean(1))
            associations[a][light]={k:correlation(metric,joint) for k,metric in spatial.items()}

    output=batch/'analysis'; output.mkdir()
    m.write(output/'summary.json',dict(status='verified_complete',primary_step=10000, support=f['support'],
        directional_support_sha256=f['directional_support_sha256'], physical=physical, held_physical_by_camera=by_camera,
        held_cohorts=cohort_endpoints, held_coverage=coverage, paired_median_metric_differences=interactions,
        associations=associations, pair_common_orientation=angle_pairs, geometry={k:distribution(v) for k,v in spatial.items()},
        orientation_replay=replay.report(), independent=independent,
        work={a:r['counters'] for a,r in [('reference',reference),('held',held),*((a,receipts[a][0]) for a in m.ARMS)]},
        elapsed={a:r['elapsed_seconds'] for a,r in [('reference',reference),('held',held),*((a,receipts[a][0]) for a in m.ARMS)]}))
    figures(output,physical,views['third'][m.HELD[0]],oracle[m.HELD[0]]['pixel_indices'])
    m.write(output/'artifact-manifest.json',dict(commit=args.commit,freeze_sha256=args.freeze_sha256,
        authorization_sha256=args.authorization_sha256, input_inventory=f['inventory'],
        archived_gate16=m.item(m.ROOT/m.G16_RESULTS), archived_gate14=m.item(m.ROOT/m.G14_RESULTS),
        receipts={a:m.item(batch/a/('recovery.json' if a in m.ARMS else 'receipt.json')) for a in m.PHASES},
        outputs={p.name:m.item(p) for p in output.iterdir()}))
    m.require(sum(p.stat().st_size for p in batch.rglob('*') if p.is_file())<f['resources']['batch_output_bytes'],
              'Gate 19 batch output cap exceeded')


def figures(output,physical,views,pixels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(11,3.2),constrained_layout=True)
    for a in METHODS:
        for ax,key in zip(axes,('median','p95','p99')):
            ax.plot(m.STEPS,[physical[str(step)][a]['held_out']['Q_source'][key] for step in m.STEPS],
                    marker='o',label=a)
            ax.set(title=f'Held source-oracle Q {key}',xlabel='Completed updates')
    axes[0].legend(fontsize=7)
    fig.savefig(output/'geometry-recovery.pdf');plt.close(fig)
    from benchmarks.bell_e11 import linear_to_srgb
    fig,axes=plt.subplots(2,3,figsize=(8.4,5.5),constrained_layout=True)
    for row,roles in enumerate((('true-Oracle',CHART,AMBIENT),('true-O1',CHART_O1,AMBIENT_O1))):
        for ax,role in zip(axes[row],roles):
            image=np.zeros((128**2,3),np.uint8)
            image[pixels]=linear_to_srgb(np.minimum(views[role][1,:,2],1))
            ax.imshow(image.reshape(128,128,3))
            ax.set_title(role);ax.axis('off')
    fig.savefig(output/'camera-11-unseen.pdf');plt.close(fig)
