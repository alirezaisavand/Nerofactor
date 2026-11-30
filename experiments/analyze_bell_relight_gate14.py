"""Verify Gate 14 raw captures and score common held observations without rendering."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_relight_gate14 as m
from benchmarks.bell_e11 import linear_to_srgb
from benchmarks.donut_recovery_v1 import numeric
from experiments.analyze_bell_material_geometry_gate13 import distribution
from experiments.donut_reconstructed_geometry_v1 import save

CONTRASTS = dict(geometry_true=('O1_true','oracle_true'),
                 oracle_material=('oracle_recovered','oracle_true'),
                 O1_material=('O1_recovered','O1_true'),
                 O1_recovered_vs_oracle_true=('O1_recovered','oracle_true'),
                 geometry_recovered=('O1_recovered','oracle_recovered'))
LUMA = np.array([.2126,.7152,.0722])


def replay(batch, f, args, cameras):
    auth = batch/'authorization.json'
    m.require(m.read(auth) == m.authorization(f,args.commit,args.freeze_sha256)
              and m.digest(auth) == args.authorization_sha256
              and m.digest(batch/'freeze.json') == args.freeze_sha256
              and (batch/'exit-code.txt').read_text().strip() == '0'
              and (batch/'container-absent.txt').read_text().strip() == 'absent'
              and (batch/'image-id.txt').read_text().strip() == f['image'], 'Gate 14 launch identity failed')
    root = batch/'render'
    r = m.read(root/'receipt.json')
    caps = f['resources']
    m.require(r['status'] == 'complete' and r['cleanup_verified'] and r['protocol'] == m.PROTOCOL
              and r['commit'] == args.commit and r['freeze_sha256'] == args.freeze_sha256
              and r['authorization_sha256'] == args.authorization_sha256 and r['image'] == f['image']
              and r['backend'] == f['backend'] and r['quadrature_controls']['status'] == 'pass'
              and r['elapsed_seconds'] < caps['inner_seconds']
              and r['host_peak_rss_bytes'] < caps['host_memory_gib'] * 1024**3
              and set(r['views']) == set(map(str,m.PANEL))
              and set(r['outputs']) == {p.name for p in root.glob('*.npz')}, 'Incomplete Gate 14 capture')
    used, data, total = set(), {}, 0
    for camera, inputs in cameras.items():
        def fetch(geometry, selected, grid, prefix):
            name = m.capture_name(camera,geometry,grid,prefix)
            m.require(name in r['outputs'] and name not in used, f'Missing or duplicate capture {name}')
            m.check(root/name,r['outputs'][name])
            record = numeric(root/name)
            m.validate_capture(record,selected['pixels'],grid)
            used.add(name)
            return record

        states, refined = m.solve_camera(inputs,fetch,total)
        saved = r['views'][str(camera)]
        m.require(refined == saved['refined_pixels'],'Gate 14 refinement sequence differs')
        for role, entries in m.gates(states).items():
            for component, gate in entries.items():
                expected = saved['convergence'][role][component]
                m.require(gate['passed'] and expected['passed'],'Gate 14 convergence failed')
                for metric in ('maximum_rgb_difference','relative_l2'):
                    np.testing.assert_allclose(gate[metric], expected[metric], rtol=0, atol=2e-12)
        total += len(refined)
        data[camera] = states
    m.require(used == set(r['outputs']) and total == r['refined_total']
              and r['counters'] == m.work(f['common_observations'],total), 'Foreign captures or work counts')
    return r,data


def support(input_masks):
    both = input_masks['positive_pool']
    oracle = input_masks['oracle_hit']
    reconstructed = input_masks['O1_hit']
    return dict(input_masks, missing_O1=oracle&~reconstructed, excess_O1=~oracle&reconstructed,
        unknown_oracle=oracle&~both, unknown_O1=reconstructed&~both,
        known_oracle=both|~oracle, known_O1=both|~reconstructed,
        known_cross_geometry=both|(~oracle&~reconstructed))


def score(target, prediction, selection, fine_to_coarse):
    if not selection.any():
        return dict(count=0)
    base = target[selection]
    error = prediction[selection]-base
    uncertainty = fine_to_coarse[selection]
    denom = np.linalg.norm(base)
    return dict(count=int(selection.sum()), rmse=float(np.sqrt(np.mean(error**2))),
                relative_l2=float(np.linalg.norm(error)/denom) if denom>0 else None,
                signed_luminance=distribution(error@LUMA),
                per_point_rgb_rmse=distribution(np.sqrt(np.mean(error**2,axis=1))),
                two_grid_difference_rmse=float(np.sqrt(np.mean(uncertainty**2))),
                two_grid_max_abs=float(abs(uncertainty).max()))


def roi_stats(values, masks):
    results = {}
    for contrast,(pred, ref) in CONTRASTS.items():
        delta = (values[pred][1]-values[ref][1])-(values[pred][0]-values[ref][0])
        results[contrast] = {name:{
            component:score(values[ref][1,:,i],values[pred][1,:,i],selection,delta[:,i])
            for i,component in enumerate(m.COMPONENTS)}
            for name,selection in masks.items()}
    return results


def prepare_results(inputs, states):
    paired = inputs['paired']
    values = {f'{geometry}_{material}':states[geometry]['components'][:,:,i]
              for geometry in m.GEOMETRIES for i,material in enumerate(m.MATERIALS)}
    # Highlight membership uses the oracle true specular luminance on common support.
    original = inputs['views']['oracle']['linear_components'][:,1]@LUMA
    relit = values['oracle_true'][1,:,1]@LUMA
    cuts = dict(original=float(np.quantile(original,.90)),relit=float(np.quantile(relit,.90)))
    masks = dict(common=np.ones(len(relit),bool), original_highlight=original>=cuts['original'],
                 relit_highlight=relit>=cuts['relit'], relit_nonhighlight=relit<cuts['relit'],
                 grazing=paired['grazing'], normal_gt15=paired['normal_degrees']>15,
                 displacement_gt01=paired['displacement']>.01, near_open_boundary=paired['near_open_boundary'])
    physical = {}
    for geometry, arm in zip(m.GEOMETRIES,m.ARMS):
        fields = inputs['fields'][geometry]
        for material, values_for_material in fields.items():
            role = f'{geometry}_{material}'
            widths = values_for_material['widths_major_minor']
            physical[role] = dict(widths=widths,gap=m.parent.old.gap(widths),
                                  color=values_for_material['color'],metallic=values_for_material['metallic'])
        prefix = arm+'_'
        recovered = physical[geometry+'_recovered']
        recovered.update(Q_error=paired[prefix+'Q_receiving'], major_bias=paired[prefix+'major_bias'],
                         minor_bias=paired[prefix+'minor_bias'], angle_eligible=paired[prefix+'orientation_eligible'],
                         angle_degrees=paired[prefix+'orientation_receiving'])
        masks[geometry+'_weak_true'] = physical[geometry+'_true']['gap']<.1
        masks[geometry+'_weak_recovered'] = ~paired[prefix+'orientation_eligible'] & (paired[prefix+'gap']<.1)
    return values,masks,physical,cuts


def physical_summary(physical):
    result = {}
    for role, field in physical.items():
        row = dict(major_width=distribution(field['widths'][:,0]),
                   minor_width=distribution(field['widths'][:,1]), width_gap=distribution(field['gap']),
                   below_gap_threshold=int((field['gap']<.1).sum()))
        if role.endswith('recovered'):
            row.update(receiving_Q_error=distribution(field['Q_error']),
                       major_bias=distribution(field['major_bias']), minor_bias=distribution(field['minor_bias']),
                       receiving_orientation_degrees=distribution(field['angle_degrees'][field['angle_eligible']]))
        result[role] = row
    return result


def associations(values, physical):
    result = {}
    for geometry in m.GEOMETRIES:
        recovered = geometry+'_recovered'
        field = physical[recovered]
        delta = values[recovered][1,:,1]-values[geometry+'_true'][1,:,1]
        target = rankdata(np.sqrt(np.mean(delta**2,axis=1)))
        metrics = {}
        for name in ('Q_error','major_bias','minor_bias','gap','angle_degrees'):
            select = field['angle_eligible'] if name=='angle_degrees' else np.ones(len(target),bool)
            x = rankdata(abs(field[name][select]))
            y = rankdata(target[select])
            metrics[name] = dict(count=len(x), spearman=float(np.corrcoef(x,y)[0,1])
                                 if len(x)>1 and np.ptp(x)>0 and np.ptp(y)>0 else None)
        result[geometry] = metrics
    return result


def raster_stats(values, masks):
    result = {}
    for name,(pred,ref) in CONTRASTS.items():
        geometry = 'O1' if pred.startswith('O1') else 'oracle'
        known = masks['known_'+geometry] if pred.split('_')[0] == ref.split('_')[0] else masks['known_cross_geometry']
        common = int(masks['positive_pool'].sum())
        count = int(known.sum())
        result[name] = dict(defined=count, common_foreground=common, defined_zero_background=count-common,
            undefined=len(known)-count,
            rmse_with_defined_zero_background={component:float(np.sqrt(
                ((values[pred][1,:,i]-values[ref][1,:,i])**2).sum()/(3*count)))
                for i,component in enumerate(m.COMPONENTS)})
    return result


def figures(out, panels, combined):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    spec_scale = max(float(np.quantile(combined['oracle_true'][1,:,1],.99)), 1e-12)
    error_scale = max(float(np.quantile(np.concatenate([
        np.sqrt(np.mean((combined[role][1,:,2]-combined['oracle_true'][1,:,2])**2,axis=1))
        for role in m.ROLES[1:]]),.99)), 1e-12)
    for camera,(values,physical,masks) in panels.items():
        ids = np.flatnonzero(masks['positive_pool'])
        def raster(rows, fill=0.):
            image = np.full((128**2,*rows.shape[1:]),fill)
            image[ids] = rows
            return image.reshape(128,128,*rows.shape[1:])
        fig, axes = plt.subplots(4,6,figsize=(12,8.1),constrained_layout=True)
        for j,title in enumerate(('Linear RGB','Specular','Major width','Minor width','Normalized width gap','RGB RMSE vs true Oracle')):
            axes[0,j].set_title(title,fontsize=9)
        for i,role in enumerate(m.ROLES):
            geometry = role.split('_')[0]
            field = physical[role]
            for j,component,scale in ((0,2,1.),(1,1,spec_scale)):
                image = np.clip(raster(values[role][1,:,component])/scale,0,1)
                image.reshape(-1,3)[masks['unknown_'+geometry]] = [1,0,1]
                axes[i,j].imshow(linear_to_srgb(image))
            for j,column in ((2,0),(3,1)):
                widths = axes[i,j].imshow(raster(field['widths'][:,column],np.nan),vmin=.04,vmax=1,cmap='viridis')
            gap = axes[i,4].imshow(raster(field['gap'],np.nan),vmin=0,vmax=1,cmap='viridis')
            error = np.sqrt(np.mean((values[role][1,:,2]-values['oracle_true'][1,:,2])**2,axis=1))
            errors = axes[i,5].imshow(raster(error,np.nan),vmin=0,vmax=error_scale,cmap='magma')
            axes[i,0].set_ylabel(role.replace('_',' '),fontsize=9)
        for ax in axes.flat:
            ax.set_xticks([]);ax.set_yticks([])
        fig.colorbar(widths,ax=axes[:,2:4],shrink=.56)
        fig.colorbar(gap,ax=axes[:,4],shrink=.56)
        fig.colorbar(errors,ax=axes[:,5],shrink=.56)
        fig.suptitle(f'Camera {camera} under rotated L2. Magenta marks undefined foreground.',fontsize=11)
        fig.savefig(out/f'camera-{camera}-comparison.pdf');plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(11,3.7),constrained_layout=True)
    for i,component in enumerate(m.COMPONENTS):
        ax = axes[i]
        for name,(pred,ref) in CONTRASTS.items():
            error = np.sort(np.sqrt(np.mean((combined[pred][1,:,i]-combined[ref][1,:,i])**2,axis=1)))
            ax.plot(error,np.arange(1,len(error)+1)/len(error),label=name.replace('_',' '))
        ax.set(title=component,xlabel='Per-point linear RGB RMSE',ylabel='Empirical cumulative fraction')
    axes[-1].legend(fontsize=6)
    fig.savefig(out/'held-error-distributions.pdf');plt.close(fig)
    return dict(rgb_exposure=1, specular_shared_display_divisor=spec_scale, rgb_error_shared_max=error_scale)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ('commit','freeze-sha256','authorization-sha256'):
        cli.add_argument('--'+flag,required=True)
    args = cli.parse_args()
    f = m.freeze(args.freeze_sha256)
    batch = Path(f['host_output'])
    out = batch/'analysis'
    m.require(not out.exists(),'Preserve previous Gate 14 analysis')
    _,cameras = m.load_inputs(m.paths())
    receipt,states = replay(batch,f,args,cameras)
    out.mkdir()
    per_camera, panels, sets, fields = {}, {}, {}, {}
    for camera, inputs in cameras.items():
        values,masks,physical,cuts = prepare_results(inputs,states[camera])
        support_masks = support(inputs['masks'])
        panels[camera] = (values,physical,support_masks)
        sets[camera] = masks
        fields[camera] = physical
        per_camera[str(camera)] = dict(cohorts=roi_stats(values,masks), highlight_specular_luminance_cuts=cuts,
            coverage={k:int(v.sum()) for k,v in support_masks.items()}, full_raster=raster_stats(values,support_masks),
            physical=physical_summary(physical),
            grid_delta={key:{comp:m.convergence(v[1,:,i],v[0,:,i]) for i,comp in enumerate(m.COMPONENTS)}
                        for key,v in values.items()})
        payload = {**{f'coverage_{k}':v for k,v in support_masks.items()},
                   **{f'cohort_{k}':v for k,v in masks.items()},
                   **{f'{role}_components_coarse_fine':v for role,v in values.items()},
                   **{f'{role}_{k}':v for role,value in physical.items() for k,v in value.items()},
                   **{f'{geometry}_{key}':states[camera][geometry][key]
                      for geometry in m.GEOMETRIES for key in ('visibility','grids')},
                   'pixel_indices':states[camera]['oracle']['pixels']}
        save(out/f'camera-{camera}-relighting.npz',payload)
    combined = {role:np.concatenate([panels[c][0][role] for c in m.PANEL],axis=1) for role in m.ROLES}
    combined_cohorts = {key:np.concatenate([sets[c][key] for c in m.PANEL]) for key in sets[m.PANEL[0]]}
    combined_support = {key:np.concatenate([panels[c][2][key] for c in m.PANEL]) for key in panels[m.PANEL[0]][2]}
    combined_fields = {role:{key:np.concatenate([fields[c][role][key] for c in m.PANEL])
                       for key in fields[m.PANEL[0]][role]} for role in m.ROLES}
    preview = figures(out,panels,combined)
    m.write(out/'summary.json',dict(status='verified_complete',protocol=m.PROTOCOL,panel=list(m.PANEL),
        conditions=list(m.ROLES),per_camera=per_camera,pooled=roi_stats(combined,combined_cohorts),
        pooled_coverage={k:int(v.sum()) for k,v in combined_support.items()},
        pooled_full_raster=raster_stats(combined,combined_support),
        physical=physical_summary(combined_fields),
        descriptive_specular_associations=associations(combined,combined_fields),display=preview,
        uncertainty='Fine minus coarse quadrature agreement, not a bound on absolute error',
        counters=receipt['counters'],refined_total=receipt['refined_total']))
    m.write(out/'artifact-manifest.json',dict(freeze_sha256=args.freeze_sha256,commit=args.commit,
        authorization_sha256=args.authorization_sha256,native_receipt=m.item(batch/'render/receipt.json'),
        files={p.name:m.item(p) for p in sorted(out.iterdir())}))
    m.require(sum(p.stat().st_size for p in batch.rglob('*') if p.is_file())<=f['resources']['output_bytes'],
              'Gate 14 batch output limit')
    print(out/'summary.json')


if __name__ == '__main__':
    main()
