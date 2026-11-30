"""Summarize the completed Gate 13 pair from verified numeric artifacts only."""
import csv
from math import sqrt
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_material_geometry_gate13_v3 as m
from experiments.analyze_bell_material_geometry_gate13 import distribution

COMMIT = 'b6e156f0303d2532ae160bf1f9aa17dc765dd682'
FREEZE_SHA = 'e2579a78b1d823622a3051083de6bd28b46dca365aaa7366e9ebd48856dbe363'
AUTH_SHA = '4e09dd68c06bf5355048efa0800d5f724a5a967a4566cae8f590852a8a1a5502'
OUT = m.ROOT/'docs/results/publication_gate13/complete-v3'
FLOOR = sqrt(.001)
SPLITS = ('fitting', 'validation', 'held_out')


def verified_batch():
    freeze = m.freeze(m.ROOT/m.FREEZE, FREEZE_SHA)
    batch = Path(freeze['host_output'])
    m.require(m.digest(batch/'freeze.json') == FREEZE_SHA and
              m.digest(batch/'authorization.json') == AUTH_SHA and
              m.read(batch/'authorization.json') == m.authorization(freeze, COMMIT, FREEZE_SHA) and
              (batch/'image-id.txt').read_text().strip() == freeze['image'], 'Foreign batch')
    m.admit(m.paths())
    receipts = {arm: m.completed(batch, arm, freeze, COMMIT, FREEZE_SHA, AUTH_SHA) for arm in m.ARMS}
    analysis = batch/'analysis'
    manifest = m.read(analysis/'artifact-manifest.json')
    m.require(manifest['commit'] == COMMIT and manifest['freeze_sha256'] == FREEZE_SHA and
              manifest['native'] == {arm: m.item(batch/arm/'recovery.json') for arm in m.ARMS} and
              set(manifest['files']) == {p.name for p in analysis.iterdir() if p.name != 'artifact-manifest.json'},
              'Foreign or incomplete analysis inventory')
    for name, identity in manifest['files'].items():
        m.check(analysis/name, identity)
    summary = m.read(analysis/'summary.json')
    m.require(summary['status'] == 'verified_complete' and summary['primary_step'] == 10000
              and summary['protocol'] == m.PROTOCOL and summary['support'] == freeze['support'],
              'Missing completed frozen verification')
    return batch, receipts, summary


def endpoint_rows(summary):
    for step, arms in summary['metrics'].items():
        for arm, splits in arms.items():
            for split, v in splits.items():
                rmse = sqrt(v['RGB_squared']['mean'])
                diffuse = sqrt(v['diffuse_squared']['mean'])
                specular = sqrt(v['specular_squared']['mean'])
                yield dict(step=int(step), arm=arm, split=split, count=v['RGB_squared']['count'],
                    rgb_rmse=rmse, rgb_relative_l2=rmse/sqrt(v['RGB_reference_squared']['mean']),
                    diffuse_rmse=diffuse, specular_rmse=specular,
                    component_residual_cosine=(rmse**2-diffuse**2-specular**2)/(2*diffuse*specular),
                    Q_median=v['Q_receiving']['median'], Q_p95=v['Q_receiving']['p95'], Q_p99=v['Q_receiving']['p99'],
                    source_Q_median=v['Q_source']['median'], source_Q_p95=v['Q_source']['p95'],
                    reference_Q_shift_median=v['Q_coordinate_frame_shift']['median'],
                    reference_Q_shift_p95=v['Q_coordinate_frame_shift']['p95'],
                    Q_at_most_005=v['Q_at_most_005'], major_mae=v['major_error']['mean'],
                    minor_mae=v['minor_error']['mean'], major_bias=v['major_bias']['mean'],
                    minor_bias=v['minor_bias']['mean'], source_major_mae=v['source_major_error']['mean'],
                    source_minor_mae=v['source_minor_error']['mean'], source_major_bias=v['source_major_bias']['mean'],
                    source_minor_bias=v['source_minor_bias']['mean'],
                    log_mean_mae=v['log_mean_error']['mean'], log_ratio_mae=v['log_ratio_error']['mean'],
                    color_mae=v['color_error']['mean'], metallic_mae=v['metallic_error']['mean'],
                    source_color_mae=v['source_color_error']['mean'], source_metallic_mae=v['source_metallic_error']['mean'],
                    orientation_eligible=v['orientation_eligible'], source_orientation_eligible=v['source_orientation_eligible'],
                    orientation_common=v['orientation_common_degrees']['count'],
                    orientation_median=v['orientation_receiving'].get('median'),
                    orientation_p95=v['orientation_receiving'].get('p95'),
                    common_orientation_median=v['orientation_common_degrees'].get('median'),
                    source_orientation_median=v['orientation_source'].get('median'),
                    minor_at_floor=v['minor_at_floor'], major_at_ceiling=v['major_at_ceiling'])


def support_and_effects(batch, summary):
    analysis = batch/'analysis'
    coverage = {r['camera']: r for r in summary['coverage']}
    per_camera = m.read(analysis/'per-camera.json')
    cameras = summary['support']['cameras']
    paired = m.read(analysis/'paired.json')
    splits = {}
    for split in SPLITS:
        ids = [row['camera'] for row in cameras if row['split'] == split]
        rows = [coverage[c] for c in ids]
        initial = [row for row in paired if row['split'] == split and row['step'] == 0]
        result = dict(coverage={k:sum(row[k] for row in rows) for k in (
            'oracle_foreground','O1_foreground','common_fitting_or_evaluation','missing','excess','undefined_O1',
            'positive_rule_exclusions')},
            exclusions_overlap={k:sum(row['exclusions_overlap'][k] for row in rows) for k in rows[0]['exclusions_overlap']},
            max_camera_initial_Q_relative_median=max(row['initial_common_plane_Q_relative']['median'] for row in initial))
        result['raster'] = {}
        for arm in m.ARMS:
            selected = [r['raster_support'] for r in per_camera if r['step']==10000 and r['arm']==arm and r['split']==split]
            totals = {k:sum(row[k] for row in selected) for k in ('raster_pixels','known_support','undefined','squared_error_sum')}
            totals['rmse_on_known_support'] = sqrt(totals['squared_error_sum']/(3*totals['known_support']))
            result['raster'][arm] = totals
        columns = {}
        prefixes = tuple(arm+'_' for arm in m.ARMS)
        names = ('Q_receiving','Q_source','RGB_squared','RGB_MC_SE_RMS')
        for camera in ids:
            with np.load(analysis/f'paired-10000-camera-{camera}.npz', allow_pickle=False) as z:
                keys = [prefix+name for prefix in prefixes for name in names]
                keys += ['paired_component_SE','grazing','normal_degrees','displacement','near_open_boundary',
                         'coordinate_only_Q_shift','normal_projection_vs_transport_Q_shift']
                keys += [k for k in ('fixed_material_RGB_squared','incident_disagreement_any') if k in z.files]
                for key in keys:
                    columns.setdefault(key, []).append(z[key])
        v = {k:np.concatenate(chunks) for k,chunks in columns.items()}
        oracle, o1 = prefixes
        q = v[o1+'Q_receiving'] - v[oracle+'Q_receiving']
        rgb = v[o1+'RGB_squared'] - v[oracle+'RGB_squared']
        result.update(paired_Q_error_delta=distribution(q), paired_RGB_MSE_delta=distribution(rgb),
            O1_larger_receiving_Q_count=int((q>0).sum()), O1_larger_RGB_MSE_count=int((rgb>0).sum()),
            O1_lower_RGB_MSE_with_larger_receiving_Q_count=int(((rgb<0)&(q>0)).sum()),
            coordinate_only_Q_shift=distribution(v['coordinate_only_Q_shift']),
            normal_projection_vs_transport_Q_shift=distribution(v['normal_projection_vs_transport_Q_shift']),
            native_rgb_se_rms={arm:sqrt(np.mean(v[arm+'_RGB_MC_SE_RMS']**2)) for arm in m.ARMS},
            paired_component_se_rms=np.sqrt(np.mean(v['paired_component_SE']**2,axis=(0,2))).tolist())
        if 'fixed_material_RGB_squared' in v:
            fixed = v['fixed_material_RGB_squared']
            result['O1_fixed_true_gate12'] = dict(support=len(fixed), rmse=sqrt(fixed.mean()),
                learned_below_fixed_count=int((v[o1+'RGB_squared']<fixed).sum()),
                learned_below_fixed_and_Q_worse_than_oracle_count=int(((v[o1+'RGB_squared']<fixed)&(q>0)).sum()))
        masks = dict(grazing=v['grazing'], normal_gt15=v['normal_degrees']>15, displacement_gt01=v['displacement']>.01,
                     near_open_boundary=v['near_open_boundary'])
        if 'incident_disagreement_any' in v:
            masks['incident_disagreement_any'] = v['incident_disagreement_any']
        result['cohorts'] = {}
        for name, mask in masks.items():
            result['cohorts'][name] = dict(count=int(mask.sum()), Q_delta=distribution(q[mask]),
                rmse={arm:sqrt(float(v[arm+'_RGB_squared'][mask].mean())) if mask.any() else None for arm in m.ARMS})
        splits[split] = result
    return splits


def trajectory_plot(rows, histories, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6), constrained_layout=True)
    labels = ('Training loss above Charbonnier floor', 'Held linear RGB RMSE', 'Held relative Q error',
              'Held signed width bias', 'Held scalar MAE', 'Held angle eligibility')
    for ax, label in zip(axes.flat, labels):
        ax.set_title(label, fontsize=10)
        ax.set_xlabel('Adam updates')
        ax.grid(alpha=.2)
    axes[0,0].set_yscale('log')
    axes[0,1].set_yscale('log')
    axes[1,2].set_ylabel('Eligible fraction')
    axes[1,0].axhline(0, color='0.6', lw=.8)
    for arm, color in zip(m.ARMS, ('#126781','#b4511f')):
        name = arm.removeprefix('K1-')
        losses = np.array([float(row['RGB_loss']) for row in histories[arm]])
        m.require((losses>FLOOR).all(), 'Recorded loss below the Charbonnier floor')
        window = 100
        axes[0,0].plot(np.arange(window,len(losses)+1,window), losses.reshape(-1,window).mean(1)-FLOOR,
                       label=name, color=color)
        points = sorted((r for r in rows if r['arm']==arm and r['split']=='held_out'),key=lambda r:r['step'])
        steps = [r['step'] for r in points]
        for ax, keys, kinds in (
            (axes[0,1], ('rgb_rmse',), ('RMSE',)),
            (axes[0,2], ('Q_median','Q_p95'), ('median','p95')),
            (axes[1,0], ('major_bias','minor_bias'), ('major','minor')),
            (axes[1,1], ('color_mae','metallic_mae'), ('color','metallic'))):
            for j, (key, kind) in enumerate(zip(keys,kinds)):
                ax.plot(steps,[r[key] for r in points],('-o','--s')[j],label=f'{name} {kind}',color=color,ms=3)
        axes[1,2].plot(steps,[r['orientation_eligible']/r['count'] for r in points],'-o',label=name,color=color,ms=3)
    for ax in axes.flat:
        ax.legend(fontsize=7)
    fig.savefig(output/'floor-aware-trajectories.pdf')
    fig.savefig(output/'floor-aware-trajectories.png',dpi=220)
    plt.close(fig)


def package():
    batch, receipts, summary = verified_batch()
    analysis = batch/'analysis'
    rows = list(endpoint_rows(summary))
    splits = support_and_effects(batch, summary)
    histories = m.read(analysis/'histories.json')
    OUT.mkdir()
    with (OUT/'metrics-by-state.csv').open('x',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    m.write(OUT/'paired-endpoint.json',dict(step=10000,split_metrics=splits,paired_component_order=['RGB','diffuse','specular']))
    trajectory_plot(rows,histories,OUT)
    execution = {}
    for arm, receipt in receipts.items():
        root = batch/arm
        spans = {}
        for step in m.STEPS:
            times = [p.stat().st_mtime for p in (root/f'step-{step:05d}').rglob('*') if p.is_file()]
            spans[str(step)] = max(times)-min(times)
        losses = np.array([row['RGB_loss'] for row in histories[arm]])
        execution[arm] = {k:receipt[k] for k in ('initial','elapsed_seconds','optimizer_returns','storage_accounting',
                          'resources','counters','cleanup_verified','native_reference_gate')}
        execution[arm].update(native_files=len(receipt['outputs']), receipt=m.item(root/'recovery.json'),
            checkpoint_hashes={n:a for n,a in receipt['outputs'].items() if n.endswith('.pth')},
            photometric_indices=receipt['outputs']['photometric-indices.u32le'],
            sampling_ledger=receipt['outputs']['sampling-tapes.jsonl'],
            observer_cost=m.read(root/'observer-cost.json'), saved_panel_artifact_spans_seconds=spans,
            charbonnier_floor=FLOOR, above_floor_first100=float(losses[:100].mean()-FLOOR),
            above_floor_last100=float(losses[-100:].mean()-FLOOR))
    files=['artifact-manifest.json','orientation-replay.json']
    files.extend(p.name for p in analysis.glob('camera-*-comparison.pdf'))
    for name in files:
        shutil.copyfile(analysis/name, OUT/name)
    m.write(OUT/'execution.json',dict(batch=str(batch), commit=COMMIT, freeze_sha256=FREEZE_SHA,
        authorization_sha256=AUTH_SHA, arms=execution, endpoint=10000,
        paired_initialization_and_tapes_verified=True, previous_failure_records_preserved=True,
        elapsed_filesystem_span_seconds=(analysis/'artifact-manifest.json').stat().st_mtime-(batch/'authorization.json').stat().st_mtime,
        analysis_and_final_arm_exit_span_seconds=(analysis/'artifact-manifest.json').stat().st_mtime-(batch/'K1-O1-exit-code.txt').stat().st_mtime))


if __name__ == '__main__':
    package()
