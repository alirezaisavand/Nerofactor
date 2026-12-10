"""Verify and evaluate the completed Bear V2 geometry after the compatibility stop."""
import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audits.bear_gate31 import SIZE, data
from audits.bell_calibration_e11 import rays
from benchmarks.bear_gate31 import receiving_rays
from benchmarks.bell_nero_gate29 import check, item, read, write
from benchmarks.bell_practical_joint_gate23 import index_hash, verify_files
from experiments.analyze_bear_gate31 import figure, geometry, phase, signed_visible_normals, summary
from experiments.bear_gate31 import approval, identity, plan
from experiments.bear_gate31_adapters import APPEARANCE_SIZE, G_KEEP
from experiments.bear_gate31_native import support_only
from experiments.prepare_bear_gate31 import stage, staged_members
from infrastructure.signatures import require
from infrastructure.stage_sources import digest


def verify_native(f, args, batch):
    require((batch/'host-exit-code.txt').read_text().strip() == '1'
            and (batch/'compatibility-exit-code.txt').read_text().strip() == '1'
            and (batch/'compatibility-container-absent.txt').read_text().strip() == 'absent'
            and not any((batch/name).exists() for name in ('material', 'held', 'held-input', 'verification.json')),
            'Unexpected original Bear batch state')
    c = read(batch/'compatibility/receipt.json')
    require(all(c.get(k) == v for k, v in identity(f, args, 'compatibility').items())
            and c['status'] == 'failed' and c['mask_policy'] == f['mask_policy']
            and c['error'] == dict(type='KeyError', message="'compatibility_native'")
            and c['work'] == dict.fromkeys(f['work']['compatibility'], 0)
            and set(p.name for p in (batch/'compatibility').iterdir()) == {'receipt.json', 'workspace'},
            'Compatibility failure or zero-work boundary differs')
    g, x = (phase(f, args, batch, role) for role in ('geometry_train', 'geometry_extract'))
    require(g['adam_returns'] == g['validation_calls']*1000 == g['periodic_saves']*1000
            == g['mask_forward_calls'] == f['work']['geometry_updates'] == 300000
            and g['step_1000_gate']['passed'] and g['step_1000_gate']['own_cpu_roundtrip']
            and g['checkpoint_loads'] == x['checkpoint_loads'] == 1
            and g['work'] == f['work']['geometry_train']
            and x['SDF_gate']['passed'] and x['work']['SDF_grid_points'] == 512**3
            and x['work']['extractions'] == 1
            and all(0 <= n <= f['work']['geometry_extract'][k] for k, n in x['work'].items()),
            'Incomplete geometry history or endpoint')
    checkpoints = batch/'geometry_train/checkpoints'
    for step in G_KEEP:
        check(checkpoints/f'model-step{step}.pth', g['retained_checkpoints'][str(step)])
    check(checkpoints/'model.pth', g['endpoint_checkpoint'])
    require(g['retained_checkpoints']['300000'] == g['endpoint_checkpoint'],
            'Endpoint checkpoint identity differs')
    witnesses = batch/'geometry_extract/SDF-witnesses.npz'
    with np.load(witnesses, allow_pickle=False) as z:
        s = x['SDF_gate']
        require(len(z['points']) == s['samples'] == x['work']['SDF_gradient_points']
                and 3*len(z['points']) == x['work']['SDF_witness_points']
                and int(z['eligible'].sum()) == s['eligible']
                and int((z['eligible'] & ~z['consistent']).sum()) == s['interior_failures']
                and int(z['signed_failed'].sum()) == s['signed_orientation_failures'],
                'Saved SDF witness counts differ')
    return g, x, c


def replay_receiving(batch, f, args, x):
    target = batch/'geometry_extract/receiving'
    path = target/'handoff.json'
    handoff = read(path)
    gate = x['material_handoff']
    require(all(handoff.get(k) == v for k, v in gate.items())
            and handoff['eligible'] and handoff['checkpoint'] == read(
                batch/'geometry_train/receipt.json')['endpoint_checkpoint']
            and all(handoff[k] == getattr(args, k) for k in ('commit', 'freeze_sha256', 'authorization_sha256')),
            'Detached native material handoff')
    verify_files(target, dict(handoff['files'], **{'handoff.json': item(path)}))
    source = Path(f['acquisition_root'])
    rows = {}
    for name, camera in f['split']['train']:
        c = str(camera)
        with np.load(target/'views'/f'{c}.npz', allow_pickle=False) as z:
            ids = z['pixel_indices']
            mask = z['hit_mask']
            require(np.array_equal(ids, np.flatnonzero(mask)) and mask.size == SIZE[0]*SIZE[1]
                    and np.array_equal(z['shader_valid'], (z['normals']*z['outgoing']).sum(1) > 0)
                    and np.isfinite(z['linear_rgb']).all(),
                    'Saved receiving observations differ')
            with Image.open(check(source/'train/mask'/f'{Path(name).stem}.png',
                                  f['acquisition_files'][f'train/mask/{Path(name).stem}.png'])) as im:
                rows[c] = support_only(z, np.asarray(im) == 255)
    require(rows == x['inventory']
            and handoff['fit_counts'] == {c: z['fitting_rows'] for c, z in rows.items()},
            'File-only fitting support replay differs')
    totals = {k: sum(z[k] for z in rows.values()) for k in next(iter(rows.values()))}
    good = totals['recovered_photo_foreground']
    pool = totals['fitting_rows']
    p, r = good/pool, good/totals['photo_hits']
    require((p, r, pool) == (gate['precision'], gate['recall'], gate['pool'])
            and p >= f['geometry_gate']['minimum_precision'] and r >= f['geometry_gate']['minimum_recall']
            and index_hash(pool) == handoff['index_sha256'], 'Replayed geometry handoff differs')
    panel = np.asarray(handoff['compatibility_pixel_ids'])
    with np.load(target/'views/49.npz', allow_pickle=False) as z:
        valid = np.flatnonzero(z['shader_valid'])
        expected = z['pixel_indices'][valid[np.linspace(0, len(valid)-1, 24, dtype=int)]]
        require(np.array_equal(expected, panel) and len(valid) == handoff['validity_count'],
                'Validation compatibility inventory differs')
    return rows, totals


def held_details(f, cameras, out, comparison):
    per_view = comparison['visible_by_camera']
    totals = {k: sum(row[k] for row in per_view.values()) for k in
              ('raster', 'reference', 'reconstructed', 'common', 'missing', 'excess',
               'reference_backfacing_excluded', 'severe_displacement_above_02', 'severe_normals_above_45')}
    h, w = APPEARANCE_SIZE
    signed, angles = [], []
    panels = {}
    for name, camera in f['split']['held_view_nvs']:
        with np.load(out/f'geometry-camera-{camera}.npz', allow_pickle=False) as z:
            a, b = z['reference_depth'], z['reconstructed_depth']
            ra, rb = np.isfinite(a), np.isfinite(b)
            common = ra & rb
            delta = a[common] - b[common]
            pose, k = cameras[name]
            _, direction = rays(pose, np.diag([w/SIZE[1], h/SIZE[0], 1.])@k, h, w)
            ref = z['reference_normal'].reshape(-1, 3)
            candidate = z['reconstructed_normal'].reshape(-1, 3)
            # Captures already store outward candidate normals. The frozen function receives raw winding.
            _, _, angle, excluded = signed_visible_normals(ref, -candidate, direction, ra.ravel(), rb.ravel())
            eligible = common.ravel() & (np.einsum('ij,ij->i', ref, -direction) > 0)
            row = per_view[str(camera)]
            require(len(angle) == int(eligible.sum()) == row['signed_normal_angle_degrees']['count']
                    and excluded == row['reference_backfacing_excluded']
                    and int((angle > 45).sum()) == row['severe_normals_above_45'],
                    'Held signed normal replay differs')
            signed.append(delta)
            angles.append(angle)
            if camera in (5, 35, 65):
                support = np.where(common, 1, np.where(ra, 2, np.where(rb, 3, 0)))
                depth = np.zeros((h, w))
                depth[common] = delta
                angle_map = np.zeros(h*w)
                angle_map[eligible] = angle
                panels[camera] = (support, np.ma.array(depth, mask=~common),
                                  np.ma.array(angle_map.reshape(h, w), mask=~eligible.reshape(h, w)))
    require(totals['raster']*2 == f['work']['offline']['held_geometry_primary_rays'],
            'Held ray accounting differs')
    total = totals['common']
    totals.update(silhouette_IoU=total/(total+totals['missing']+totals['excess']),
                  precision=total/totals['reconstructed'], recall=total/totals['reference'],
                  signed_depth=summary(np.concatenate(signed)),
                  absolute_displacement=summary(abs(np.concatenate(signed))),
                  signed_normal_degrees=summary(np.concatenate(angles)))
    return totals, panels


def figures(out, panels, validation, mask):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(3, 3, figsize=(8.5, 9.2), layout='constrained')
    colors = ['#191b25', '#d9ddd9', '#2b88ad', '#e69f00']
    for row, (camera, (support, depth, angle)) in enumerate(sorted(panels.items())):
        ax = axes[row]
        ax[0].imshow(support, cmap=ListedColormap(colors), vmin=-.5, vmax=3.5)
        d = ax[1].imshow(depth, cmap='RdBu_r', vmin=-.04, vmax=.04)
        a = ax[2].imshow(angle, cmap='magma', vmin=0, vmax=90)
        for p in ax:
            p.set_xticks([]); p.set_yticks([])
        ax[0].set_ylabel(f'Camera {camera}')
    for ax, title in zip(axes[0], ('Closest-hit support', 'Scan minus estimated depth', 'Signed normal angle')):
        ax.set_title(title)
    axes[0, 0].legend(handles=[Patch(color=c, label=l) for c, l in zip(colors[1:], ('Both', 'Missing', 'Excess'))],
                      loc='lower right', fontsize=8)
    fig.colorbar(d, ax=axes[:, 1], shrink=.56, label='Normalized units', extend='both')
    fig.colorbar(a, ax=axes[:, 2], shrink=.56, label='Degrees', extend='max')
    fig.savefig(out/'held-support-depth-normal-errors.pdf', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(8, 5.3), layout='constrained')
    for plot, key in ((axes[0, 0], 'psnr'), (axes[0, 1], 'ssim')):
        plot.plot([row['step'] for row in validation], [row[key] for row in validation], color='#31688e')
    axes[0, 0].set_ylabel('Camera 49 PSNR (dB)')
    axes[0, 1].set_ylabel('Camera 49 SSIM')
    for key, color in (('foreground', '#31688e'), ('background', '#ca6636')):
        values = np.asarray([row[key] for row in mask]).reshape(-1, 50)
        axes[1, 0].plot(np.arange(1000, 300001, 1000), values.mean(1), label=key, color=color)
    axes[1, 0].legend(frameon=False)
    axes[1, 0].set_ylabel('Mean mask term per 1k updates')
    axes[1, 1].plot([row['step'] for row in mask], [row['weight'] for row in mask], color='#555555')
    axes[1, 1].set_ylabel('Mask coefficient')
    for ax in axes.flat:
        ax.set_xlabel('Geometry updates')
        for step in (15000, 30000, 50000):
            ax.axvline(step, color='#bbbbbb', linestyle=':', linewidth=.7, zorder=0)
    fig.savefig(out/'geometry-trajectories.pdf')
    plt.close(fig)


def run(batch, out):
    start = time.monotonic()
    args = SimpleNamespace(freeze_sha256=digest(batch/'freeze.json'),
                           authorization_sha256=digest(batch/'authorization.json'),
                           commit=read(batch/'authorization.json')['commit'])
    f = plan(args.freeze_sha256)
    approval(f, args, batch/'authorization.json')
    require(batch == Path(f['output']) and out.parent == batch.parent
            and {key: version(key) for key in f['cpu_runtime']} == f['cpu_runtime'],
            'Frozen CPU environment or output identity differs')
    g, x, c = verify_native(f, args, batch)
    rows, fit_totals = replay_receiving(batch, f, args, x)
    out.mkdir()
    ref = data()
    require(ref['split'] == f['split'], 'Detached held camera inventory')
    held = out/'held-input'
    roles = ('held_view_nvs',)
    cal = check(Path(f['held_calibration']), f['held_calibration_identity'])
    files = stage(held, cal.parent, ref, roles)
    cameras = staged_members(held, files, roles, f['split'])
    selected = check(batch/'geometry_extract/candidate.ply', x['geometry']['mesh'])
    require(item(selected) == read(batch/'geometry_extract/receiving/handoff.json')['mesh'],
            'Detached receiving mesh')
    comparison = geometry(f, selected, cameras, out)
    totals, panels = held_details(f, cameras, out, comparison)
    mask = [json.loads(line) for line in (batch/'geometry_train/mask-components.jsonl').read_text().splitlines()]
    require([row['step'] for row in mask] == list(range(20, 300001, 20)), 'Incomplete mask trajectory')
    validation = []
    for i, line in enumerate((batch/'geometry_train/logs/val.txt').read_text().splitlines(), 1):
        values = line.split()
        require(values[0] == 'val', 'Unexpected native validation row')
        validation.append(dict(step=i*1000, **{k.rsplit('-', 1)[-1]: float(v)
                              for k, v in zip(values[1::2], values[2::2])}))
    require(len(validation) == g['validation_calls']
            and abs(validation[-1]['psnr'] - g['last_validation']['native_PSNR']) <= 5e-6,
            'Native validation trajectory differs')
    with (out/'geometry-validation.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, list(validation[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(validation)
    figure(f, out, batch, held, False)
    figures(out, panels, validation, mask)
    write(out/'geometry-results.json', dict(identity(f, args, 'offline-geometry-after-compatibility-failure'),
          geometry=comparison, held_pooled=totals, fitting_pooled=fit_totals, fitting_by_camera=rows,
          handoff=x['material_handoff'], mesh=x['geometry'], SDF_gate=x['SDF_gate'],
          material_status='unstarted after compatibility dispatch failure', compatibility_error=c['error']))
    write(out/'geometry-verification.json', dict(identity(f, args, 'offline-geometry-after-compatibility-failure'),
          status='complete_geometry_only', original_host_exit=1, original_frozen_verifier_ran=False,
          archived_compatibility_work=c['work'], work=f['work']['offline'], elapsed_seconds=time.monotonic()-start,
          receipts={k: item(batch/k/'receipt.json') for k in ('geometry_train', 'geometry_extract', 'compatibility')},
          geometry_results=item(out/'geometry-results.json'),
          artifacts={p.relative_to(out).as_posix(): item(p) for p in sorted(out.rglob('*')) if p.is_file()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.batch, args.output)


if __name__ == '__main__':
    main()
