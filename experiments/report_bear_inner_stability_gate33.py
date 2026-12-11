"""Summarize Gate 33 from authenticated numeric captures and frozen scores."""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.bell_nero_gate29 import check, item, read, write
from experiments import bear_inner_stability_gate33 as gate


ARMS = ('control', gate.ARM)
LABELS = ('Original normalization', 'Continuous normalization')
STYLES = ('-', '--')
COLORS = ('#005f8a', '#b64300')
REGIONS = ('whole', 'tray_floor', 'tray_inner_walls', 'tray_rim', 'bear_body', 'ambiguous_or_other')


def load_inputs(batch):
    for name, expected in (('host-exit-code.txt', '0'), ('verify-exit-code.txt', '0'),
                           (f'{gate.ARM}-exit-code.txt', '0'),
                           (f'{gate.ARM}-container-absent.txt', 'absent')):
        if (batch / name).read_text().strip() != expected:
            raise ValueError(f'Incomplete Gate 33 exit record {name}')
    verifier = read(batch / 'verification.json')
    f = gate.plan(gate.digest(batch / 'freeze.json'))
    if verifier['status'] != 'complete' or Path(f['output']) != batch:
        raise ValueError('Detached Gate 33 verification')
    science = read(check(batch / 'analysis.json', verifier['analysis']))
    control = gate.control_inputs(f)
    native = batch / gate.ARM
    receipt = read(check(native / 'receipt.json', verifier['verified'][f'{gate.ARM}/receipt.json']))
    roots, receipts = (control.root, native), (control.receipt, receipt)
    ledgers = []
    for name, root in zip(ARMS, roots):
        with check(root / gate.prior.observer.LEDGER, verifier['stability_ledgers'][name]).open() as stream:
            ledgers.append([json.loads(line) for line in stream])
    return science, verifier, roots, receipts, ledgers


def snapshot_arrays(roots, receipts, step):
    leaf = f'snapshot-{step:04d}.npz'
    arrays = []
    for root, receipt in zip(roots, receipts):
        with np.load(check(root / leaf, receipt['snapshots'][str(step)]['identity']), allow_pickle=False) as source:
            arrays.append({key: source[key] for key in ('raw_SDF', 'fg_acc', 'acc')})
    return arrays


def grid_comparison(pairs):
    left, right = (a['raw_SDF'] for a in pairs)
    delta = right.astype(np.float64) - left
    return dict(exact=np.array_equal(left, right), nodes=int(left.size),
                max_abs=float(np.max(abs(delta))), rms=float(np.sqrt(np.mean(delta**2))),
                sign_changes=int(np.count_nonzero((left < 0) != (right < 0))),
                fitting_opacity={k: dict(exact=np.array_equal(pairs[0][k], pairs[1][k]),
                    max_abs=float(np.max(abs(pairs[1][k] - pairs[0][k])))) for k in ('fg_acc', 'acc')})


def ledgers_comparison(ledgers):
    sample_fields = ('candidates', 'positive', 'above_threshold', 'mean_hinge', 'maximum_hinge')
    differences = []
    for old, new in zip(*ledgers):
        fields = [f'{term}.{key}' for term in ('inner', 'outer') for key in sample_fields
                  if old[term][key] != new[term][key]]
        fields += [f'{term}.weighted_loss' for term in ('inner', 'outer')
                   if old[term]['weighted_loss'] != new[term]['weighted_loss']]
        if fields:
            differences.append(dict(step=old['step'], fields=fields))
    return dict(first_unequal_observation=differences[0] if differences else None,
                first_unequal_hinge_summary=next((v for v in differences if any(
                    not k.endswith('.weighted_loss') for k in v['fields'])), None),
                unequal_updates=len(differences),
                positive_inner_rows={k:[z for z in rows if z['inner']['positive']] for k, rows in zip(ARMS, ledgers)})


def continuation_metadata(roots, receipts, verifier):
    summaries = {}
    for name, root, receipt in zip(ARMS, roots, receipts):
        state_path = root / 'continuation-state.json'
        rng_path = root / 'continuation-rng.npz'
        inventory = verifier if name != 'control' else read(root.parent / 'verification.json')
        check(state_path, inventory['verified'][f'{gate.ARM}/continuation-state.json'])
        check(rng_path, inventory['verified'][f'{gate.ARM}/continuation-rng.npz'])
        state = read(state_path)
        with np.load(rng_path, allow_pickle=False) as rng:
            rng_catalog = {k: dict(shape=list(rng[k].shape), dtype=str(rng[k].dtype)) for k in rng.files}
        summaries[name] = dict(checkpoint=receipt['endpoint_checkpoint'], state=item(state_path),
                               rng=item(rng_path), rng_catalog=rng_catalog,
                               cursor=state['train_ray_cursor'], yielded=state['dummy_loader_yielded'],
                               loader_base_seed=state['loader_base_seed'],
                               scheduler=receipt['scheduler'], ray_pool=receipt['ray_pool_size'])
    return summaries


def flat_stats(row):
    return {f'{key}_{label}': value
            for key in ('absolute_depth', 'signed_depth', 'signed_normal_degrees')
            for label, value in zip(('median', 'p90', 'p95', 'p99'), row[key]['quantiles'] or [None]*4)}


def save_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def section_figure(path, grids):
    fig, axes = plt.subplots(2, len(grids), figsize=(10.4, 4.5), layout='constrained',
                             sharex='row', sharey='row')
    coords = np.linspace(-1, 1, 64)
    xi = int(np.argmin(abs(coords - .17)))
    for col, (step, pair) in enumerate(grids.items()):
        for arm, capture in enumerate(pair):
            yz = capture['raw_SDF'][xi].T
            for ax in axes[:, col]:
                if yz.min() < 0 <= yz.max():
                    ax.contour(coords, coords, yz, levels=[0], colors=[COLORS[arm]],
                               linestyles=[STYLES[arm]], linewidths=1.15)
        axes[0, col].set_title(f'{step:,} updates')
        for row, limits in enumerate(((-.8, .8, -.65, .85), (-.30, .48, -.12, .16))):
            ax = axes[row, col]
            ax.axis(limits)
            ax.set_aspect('equal')
            ax.grid(alpha=.18)
    for ax in axes[1]:
        ax.set_xlabel('Scan y')
    axes[0, 0].set_ylabel('Scan z')
    axes[1, 0].set_ylabel('Scan z, tray region')
    handles = [plt.Line2D([], [], color=c, linestyle=s, label=l) for c, s, l in zip(COLORS, STYLES, LABELS)]
    fig.legend(handles=handles, loc='outside lower center', ncol=2, frameon=False, fontsize=8)
    fig.suptitle(f'Raw SDF zero contours at scan x = {coords[xi]:.3f}', fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def gradient_figure(path, science, ledgers):
    fig, axes = plt.subplots(2, 2, figsize=(8.7, 6.3), layout='constrained')
    for i, ledger in enumerate(ledgers):
        losses = [row for row in ledger if row['inner']['positive']]
        axes[0, 0].scatter([r['step'] for r in losses], [r['inner']['mean_hinge'] for r in losses],
                           s=12, color=COLORS[i], marker=('o','x')[i], label=LABELS[i])
        gradients = science['gradient_comparison']
        steps = [g['step'] for g in gradients]
        rows = [g[('control','continuous')[i]] for g in gradients]
        axes[0, 1].plot(steps, [r['inner']['weighted_gradient_norm'] for r in rows], 'o',
                        color=COLORS[i], ms=4)
        axes[1, 0].plot(steps, [r['Adam_exp_avg_sq_norm'] for r in rows], STYLES[i]+'o',
                        color=COLORS[i], ms=3)
        axes[1, 1].plot(steps, [r['actual_SDF_delta_L2'] for r in rows], STYLES[i]+'o',
                        color=COLORS[i], ms=3)
    axes[0, 0].axhline(1.e-5, color='0.5', linestyle=':', label='Original switch')
    axes[0, 0].set_yscale('log')
    axes[0, 0].legend(frameon=False, fontsize=7)
    axes[0, 1].set_yscale('symlog', linthresh=.001)
    axes[1, 0].set_yscale('log')
    for ax, title in zip(axes.flat, ('Active-update mean inner hinge', 'Fixed-probe inner gradient L2',
                                    'Adam second-moment L2', 'Actual SDF parameter update L2')):
        ax.set_title(title)
        ax.set_xlabel('Pre-update iteration')
        ax.grid(alpha=.2)
    fig.savefig(path)
    plt.close(fig)


def main(batch, out):
    science, verifier, roots, receipts, ledgers = load_inputs(batch)
    grids = {step: snapshot_arrays(roots, receipts, step) for step in gate.core.study.SNAPSHOTS}
    geometry = []
    reduced = {}
    for arm in ARMS:
        reduced[arm] = {}
        snapshots = science['records'][arm]['snapshots']
        for step in sorted(snapshots, key=int):
            score = snapshots[step]
            keys = ('held_pooled_support', 'pooled_regions', 'surface', 'opacity', 'negative_cell_volume',
                    'inside_negative_nodes', 'outside_negative_nodes', 'topology', 'fixed_grid_stability_witness')
            reduced[arm][step] = {k: score[k] for k in keys if k in score}
            for region in REGIONS:
                stat = score['pooled_regions'][region]
                support = score['held_pooled_support']
                geometry.append(dict(arm=arm, step=int(step), region=region,
                    reference=stat['reference'], common=stat['common'], missing=stat['missing'],
                    excess=support['excess'] if region=='whole' else None, **flat_stats(stat),
                    depth_gt_02=stat['severe_displacement_above_02'], normal_gt_45=stat['severe_normals_above_45'],
                    reference_backfacing_excluded=stat['reference_backfacing_excluded']))
    write(out / 'paired-summary.json', dict(stability=science['stability'], geometry=reduced,
          gradient_comparison=science['gradient_comparison'], grid_comparison={k: grid_comparison(v) for k,v in grids.items()},
          activation_comparison=ledgers_comparison(ledgers), offline_work=science['offline_work'],
          continuation=continuation_metadata(roots, receipts, verifier)))
    save_csv(out / 'geometry-regions.csv', geometry)
    section_figure(out / 'sdf-sections.pdf', {k: grids[k] for k in (500,750,1000)})
    gradient_figure(out / 'inner-hinges-and-adam.pdf', science, ledgers)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    main(args.batch.resolve(), args.out.resolve())
