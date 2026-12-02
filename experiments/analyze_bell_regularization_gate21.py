"""Compare the two diffuse-white settings using verified, numeric evidence."""
import numpy as np

from benchmarks import bell_regularization_gate21 as m
from experiments import analyze_bell_joint_gate20 as baseline
from experiments.bell_illumination_reference_gate15 import reference_view


CONTROL, CANDIDATE = 'Joint Ambient + white', 'Joint Ambient without white'


def analyze(f,args,p,batch,verify_training,verify_held):
    new,history = verify_training(f,args,p,batch)
    integration = verify_held(f,args,p,batch)
    old,old_held = m.control_receipts(f,p)
    old_batch = p['gate20_v2']
    archived = m.read(m.check(old_batch/'analysis/summary.json',f['control']['summary']))
    m.require(archived['support']==f['support'] and archived['directional_support_sha256']==f['directional_support_sha256'],
              'Comparator and candidate support differ')
    refs,_,known_held = m.archives(f,p)
    views = m.gate19.dataset(f,p,'oracle',refs)[1]
    metric = baseline.metric
    cohort = metric.held_cohorts(views)
    split = {row['camera']:row['split'] for row in f['support']['cameras']}
    root = batch/m.AMBIENT
    control_root = p['gate20_v1']/m.AMBIENT
    replay = baseline.OrientationReplay()
    endpoint = metric.endpoint_reader(replay)
    physical, lighting, by_camera, held_cohorts, angles = {}, {}, {}, {}, {}
    signed_color = {}
    for step in m.STEPS:
        groups = {name:[] for name in sorted(set(split.values()))}
        step_key = str(step)
        for c,d in views.items():
            point, export = metric.material_metrics(root,step,c,d,endpoint)
            groups[split[c]].append(point)
            if step==0:
                name = f'step-00000/camera-{c}/materials.npz'
                z0 = m.numeric(m.check(control_root/name,old['outputs'][name]))
                for key in ('hit_mask','kd','metallic','Q_tensor_direct','linear_rgb'):
                    np.testing.assert_array_equal(export[key],z0[key])
            if step==10000 and c in m.HELD:
                name = f'step-10000/camera-{c}'
                for path in (f'{name}/materials.npz',f'{name}-errors.npz'):
                    m.check(control_root/path,old['outputs'][path])
                prior,_ = metric.material_metrics(control_root,step,c,d,endpoint)
                both = prior['orientation_eligible'] & point['orientation_eligible']
                angles[c] = {arm:val['orientation_receiving'][both] for arm,val in
                             ((CONTROL,prior),(CANDIDATE,point))}
                by_camera[str(c)] = metric.broad_metrics(point)
                held_cohorts[str(c)] = {k:baseline.summarize(point,keep) for k,keep in cohort[c].items()}
                signed_color[c] = export['kd'][export['hit_mask']]-d['color']
        physical[step_key] = {CONTROL:archived['physical'][step_key][m.AMBIENT],
                              CANDIDATE:{name:metric.broad_metrics(metric.concatenate(group))
                                         for name,group in groups.items()}}
        light = m.numeric(root/f'step-{step:05d}/illumination.npz')
        lighting[step_key] = {CONTROL:archived['lighting'][step_key][m.AMBIENT],CANDIDATE:baseline.light_metrics(light)}
        if step==0:
            name = 'step-00000/illumination.npz'
            control_map = m.numeric(m.check(control_root/name,old['outputs'][name]))
            np.testing.assert_array_equal(light['linear_RGB'],control_map['linear_RGB'])
        if step==10000:
            pooled = metric.concatenate(groups['held_out'])
            cohort_arrays = {k:np.concatenate([cohort[c][k] for c in views if c in m.HELD]) for k in cohort[m.HELD[0]]}
            held_cohorts['pooled'] = {k:baseline.summarize(pooled,keep) for k,keep in cohort_arrays.items()}

    contrasts = {key:value for key,value in baseline.CONTRASTS.items() if key.startswith(m.AMBIENT+'/')}
    from experiments.bell_regularization_gate21 import overlay
    scores = overlay(baseline.render_scores,CONTRASTS=contrasts)
    coverage = archived['coverage']
    comparison, combined = {}, {}
    for c in m.HELD:
        d = views[c]
        pix = d['pixel_indices']
        path = f'camera-{c}.npz'
        capture = m.numeric(batch/'held'/path)
        control = m.numeric(m.check(old_batch/'held'/path,old_held['outputs'][path]))
        for z in (capture,control):
            np.testing.assert_array_equal(pix,z['pixels'])
        v = {role:capture['components'][:,:,j] for j,role in enumerate(m.ROLES)}
        prior_v = {role:control['components'][:,:,m.original.ROLES.index(role)] for role in m.ROLES}
        v['true/L1'] = reference_view(refs,d,c)['components'][:,:,0]
        third = m.gate19.archived_held(p,'third',c,known_held)
        np.testing.assert_array_equal(third['pixels'],pix)
        v['true/third'] = third['components'][:,:,m.g16.ROLES['third'].index('truth')]
        comparison[str(c)] = scores(v,cohort[c],coverage[str(c)])
        for role,array in v.items():
            combined.setdefault(role,[]).append(array)
        if c==m.HELD[0]:
            example = dict(v)
            for light in m.LIGHTS:
                example[f'{CONTROL}/{light}'] = prior_v[f'{m.AMBIENT}/{light}']
                example[f'{CANDIDATE}/{light}'] = v[f'{m.AMBIENT}/{light}']
            example_pixels = pix

    joined = {role:np.concatenate(z,axis=1) for role,z in combined.items()}
    joined_cohorts = {k:np.concatenate([cohort[c][k] for c in m.HELD]) for k in cohort[m.HELD[0]]}
    comparison['pooled'] = scores(joined,joined_cohorts,coverage['pooled'])
    orientation = {arm:baseline.distribution(np.concatenate([row[arm] for row in angles.values()]))
                   for arm in (CONTROL,CANDIDATE)}
    gradients = {str(row['completed_updates']):row['gradient_interactions']
                 for row in history if 'gradient_interactions' in row}
    photo_windows = [dict(start=i+1,end=i+500,mean_above_floor=float(
        np.mean([r['RGB_loss'] for r in history[i:i+500]])-metric.FLOOR)) for i in range(0,10000,500)]
    out = batch/'analysis'
    out.mkdir()
    summary = dict(status='verified_complete',primary_step=10000,physical=physical,lighting=lighting,
        held_physical_by_camera=by_camera,held_physical_cohorts=held_cohorts,common_eligible_orientation=orientation,
        held_mean_signed_color_error=np.concatenate(list(signed_color.values())).mean(axis=0).tolist(),
        candidate_held=comparison,control_held={c:{k:v for k,v in row.items() if k in contrasts}
                                                for c,row in archived['independent'].items()},
        compensation={CONTROL:archived['light_material_residual_interaction'][m.AMBIENT],
                      CANDIDATE:baseline.light_interaction(joined,m.AMBIENT)},
        coverage=coverage,support=f['support'],orientation_replay=replay.report(),
        gradient_probes=gradients,control_training=archived['training'][m.AMBIENT],photo_windows=photo_windows,
        work=new['counters'],elapsed_seconds=new['elapsed_seconds'],held_work=integration['counters'],
        held_elapsed_seconds=integration['elapsed_seconds'],convergence=integration['views'])
    m.write(out/'summary.json',summary)
    plot(out,summary,example,example_pixels,{
        CONTROL:m.numeric(m.check(control_root/'step-10000/illumination.npz',old['outputs']['step-10000/illumination.npz'])),
        CANDIDATE:m.numeric(root/'step-10000/illumination.npz')})
    write_report(out,summary)
    m.write(out/'artifact-manifest.json',dict(
        commit=args.commit,freeze_sha256=args.freeze_sha256,authorization_sha256=args.authorization_sha256,
        control_training=f['archived_ambient']['identity'],control_held=f['control'],
        receipts={rel:m.item(batch/rel) for rel in (f'{m.AMBIENT}/recovery.json','held/receipt.json')},
        outputs={path.name:m.item(path) for path in sorted(out.iterdir())}))
    m.require(sum(x.stat().st_size for x in batch.rglob('*') if x.is_file())<f['resources']['batch_output_bytes'],
              'Gate 21 batch output cap exceeded')


def plot(out,s,v,pix,maps):
    from experiments.bell_regularization_gate21 import overlay
    inherited_plot = overlay(baseline.plot,(
        ('plt.subplots(3,4,figsize=(10,7.4)','plt.subplots(3,3,figsize=(9,7.4)'),
        ("f'{m.KNOWN}/{reference_light}',*(f'{arm}/{light}' for arm in m.ARMS)",
         "*(f'{arm}/{light}' for arm in METHODS)"),
        ("('True Oracle','Known Ambient','Joint Ambient','Joint D2')[col]","('True Oracle',*METHODS)[col]"),
        ('if col<2 else light','if col==0 else light'),
        ('plt.subplots(2,3,figsize=(10.5,4)','plt.subplots(2,2,figsize=(8,4)'),
        ("truth=maps[m.KNOWN]['known_linear_RGB']","truth=maps[METHODS[0]]['known_linear_RGB']"),
    ),METHODS=(CONTROL,CANDIDATE))
    inherited_plot(out,s['physical'],s['lighting'],v,pix,maps)


def write_report(out,s):
    def row(arm):
        x = s['physical']['10000'][arm]['held_out']
        q = x['Q_receiving']
        l = s['lighting']['10000'][arm]
        held = s['control_held' if arm==CONTROL else 'candidate_held']['pooled']
        rgb = [held[f'{m.AMBIENT}/{name}']['cohorts']['all']['RGB']['rmse'] for name in
               ('estimated_vs_L1_truth','L1_vs_L1_truth','third_vs_third_truth')]
        values = [q['median'],q['p95'],q['p99'],x['major_error']['mean'],x['minor_error']['mean'],
                  s['common_eligible_orientation'][arm].get('p95',float('nan')),x['color_error']['mean'],
                  l['relative_L2'],l['gain_aligned_relative_L2'],*rgb]
        return '| '+arm+' | '+' | '.join(f'{value:.6g}' for value in values)+' |'

    common = s['common_eligible_orientation'][CANDIDATE]['count']
    text = ['# Gate 21 · Joint Ambient diffuse-white control','',
            '| Fixed 10k endpoint | Q med | Q p95 | Q p99 | Major MAE | Minor MAE | Common angle p95 (°) | Color MAE | Light L2 raw | Light L2 aligned | Estimated-light RGB RMSE | True-L1 RGB RMSE | Unseen RGB RMSE |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
            row(CONTROL),row(CANDIDATE),'',
            f'{common:,} common orientation-eligible held observations. Estimated-light scores use true-L1 targets. '
            'Light gain alignment is evaluation-only for the illumination metric. Numerical uncertainty and fixed cohort results are in summary.json.']
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n')
