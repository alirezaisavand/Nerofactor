"""File-only Gate 15 replay, fixed endpoint comparisons and exploratory sensitivity associations."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_illumination_gate15 as m
from benchmarks.bell_known_l2_v1 import validate_map, verify_routes
from benchmarks.donut_recovery_v1 import numeric
from benchmarks.neural_observation_e16 import compatibility
from experiments import analyze_bell_material_geometry_gate13 as previous
from experiments.analyze_bell_material_geometry_gate13_v3 import endpoint_reader
from experiments.analyze_bell_relight_gate14 import score
from experiments.bell_illumination_reference_gate15 import archived_held, paired, reference_view, verified_phase
from infrastructure.bell_orientation_replay_gate13 import OrientationReplay

ALL = ('L0',*m.ARMS)
FLOOR = np.sqrt(.001)


def launched(batch,phase):
    m.require((batch/f'{phase}-exit-code.txt').read_text().strip()=='0' and
              (batch/f'{phase}-container-absent.txt').read_text().strip()=='absent',
              'Phase failed or unverified owned process cleanup')


def verify_captures(batch, f, args, p, phase):
    launched(batch,phase)
    root = verified_phase(f,args,phase,batch/phase)
    r = m.read(root/'receipt.json')
    reference = phase=='references'
    roles = ('true',) if reference else m.ARMS
    maximum = m.REFINE_REFERENCE if reference else m.REFINE_HELD
    cameras = m.parent.panel() if reference else m.HELD
    vertices,_ = m.parent.g.mesh_arrays(p['oracle']/'geometry/mesh.ply')
    bounds = np.stack([vertices.min(0),vertices.max(0)]).astype(float)
    total,points,used = 0,0,set()
    for camera in cameras:
        view,_ = m.parent.view(camera,'oracle',p,bounds)
        if reference:
            assembled = reference_view(root,view,camera)
        else:
            assembled = numeric(root/f'camera-{camera}.npz')
        record = r['cameras'][str(camera)]
        if reference and camera in m.HELD:
            state = archived_held(p,view,camera)
            m.require(record['provenance']=='Gate 14 true Oracle' and not record['refined_pixels'],
                      'Archived held targets must be reused')
        else:
            def fetch(ids,grid,kind):
                name = f'{camera}-{kind}-{grid}.npz'
                used.add(name)
                return numeric(root/name)
            state,refined,gates = paired(view['pixel_indices'],fetch,roles,total,maximum)
            m.require(refined==record['refined_pixels'],'Paired refinement replay differs')
            for role,components in gates.items():
                for name,gate in components.items():
                    saved = record['convergence'][role][name]
                    m.require(saved['passed'] and gate['passed'],'Component convergence failed')
                    for metric in ('maximum_rgb_difference','relative_l2'):
                        np.testing.assert_allclose(gate[metric],saved[metric],rtol=0,atol=2e-12)
            if not reference:
                # Gate 14 used the same baseline nodes and Oracle hits, without refinement.
                archived = archived_held(p,view,camera)
                for k,grid in enumerate(m.BASE):
                    baseline = numeric(root/f'{camera}-base-{grid}.npz')
                    np.testing.assert_array_equal(baseline['visibility'],archived['visibility'][k])
            points += len(view['pixel_indices'])
            total += len(refined)
        for key in assembled:
            np.testing.assert_array_equal(assembled[key],state[key])
        used.add(f'camera-{camera}.npz')
    counters = m.angular_work(points,total,len(roles))
    if reference:
        from infrastructure.bell_illumination_sensitivity_gate15 import matrices
        sensitivity = f['sensitivity']
        counters.update(sensitivity_BRDF=sensitivity['BRDF_point_directions'],
                        sensitivity_light_weighted=sensitivity['light_weighted_directions'],
                        sensitivity_environment=sensitivity['environment_point_directions'])
        probes = [x['probe'] for x in r['sensitivity']]
        m.require(probes==[x['index'] for x in sensitivity['probes']],'Sensitivity probe order differs')
        for i in probes:
            name = f'probe-{i}.npz'
            used.add(name)
            archive = numeric(root/name)
            np.testing.assert_array_equal(matrices(archive['radiance']),archive['jacobian'])
    m.require(set(r['outputs'])==used and counters==r['counters'] and total==r['refined_total']
              and r['protocol']==m.PROTOCOL and r['quadrature_controls']['status']=='pass'
              and r['elapsed_seconds']<f['resources']['reference_inner_seconds' if reference else 'held_inner_seconds']
              and r['host_peak_RSS']<64*1024**3,'Exact independent work or resource verification failed')
    return r


def verify_training(batch,f,args,arm,control,p):
    launched(batch,arm)
    root = batch/arm
    r = m.read(root/'recovery.json')
    work = f['arms'][arm]['work']
    archive_outputs = {x.relative_to(root).as_posix():x for x in root.rglob('*') if x.is_file()
                       and x.name not in ('recovery.json','progress.json')}
    m.require(r['status']=='complete' and r['scientific_work_complete'] and r['cleanup_verified']
              and r['optimizer_returns']==10000 and r['counters']==work and r['initial']==control['initial']
              and r['freeze_sha256']==args.freeze_sha256 and r['commit']==args.commit
              and r['authorization_sha256']==args.authorization_sha256 and r['effective_shader']==m.parent.SHADER
              and r['policy']==m.parent.POLICY and r['backend']==f['backend']
              and r['protocol']==m.PROTOCOL and r['arm']==arm and r['benchmark_sha256']==m.parent.GENERATION
              and r['dataset_admission_sha256']==m.parent.ADMISSION and r['trainable_parameters']==control['trainable_parameters']
              and set(archive_outputs)==set(r['outputs'])
              and r['elapsed_seconds']<f['resources']['inner_seconds']
              and r['resources']['host_peak_RSS']<64*1024**3
              and [x['step'] for x in r['saved_endpoints']]==m.STEPS
              and m.read(root/'initial-physical-parity.json')==dict(status='pass',illumination='L0',cameras=128),
              'Incomplete or foreign recovery history')
    for name,identity in r['outputs'].items():
        m.check(archive_outputs[name],identity)
    for name in ('initial.json','photometric-indices.u32le','sampling-tapes.jsonl'):
        m.check(root/name,f['additional_inputs']['L0'][name])
    m.require(sorted(x.name for x in root.glob('checkpoint-*.pth'))==[f'checkpoint-{s:05d}.pth' for s in m.STEPS[1:]]
              and r['storage_accounting']['peak_observed_bytes']<f['resources']['output_bytes_per_arm'],
              'Endpoint or incremental output cap differs')
    audit = r['known_lighting_audit']
    count = 32 if arm=='L1' else 64
    verify_routes(audit['routes'],dict(compatibility=count,paired=0,training=10000,
                                      evaluation=work['shader_calls']-10000-count,illumination_map=len(m.STEPS)))
    m.require(audit['learned_module_calls']==0 and audit['checkpoints']==control['known_lighting_audit']['checkpoints'],
              'Known-light state changed')
    history = training_history(root)
    control_history = training_history(p['L0'])
    m.require([x['lr'] for x in history]==[x['lr'] for x in control_history]
              and all(x['illumination']==m.schedule(arm,i) for i,x in enumerate(history))
              and history[0]['parameter_displacement_L1']==0<history[1]['parameter_displacement_L1']
              and all(x['gradient_groups']['outer_light']==x['gradient_groups']['inner_light']==0 for x in history),
              'Training stream, scheduler, or light gradients differ')
    probes = [x for x in history if 'gradient_interactions' in x]
    m.require([x['completed_updates'] for x in probes]==[1,*m.STEPS[1:]] and
              all(x['gradient_interactions']['terms']['diffuse_white']['gradient_l2']==0 for x in probes),
              'Known-environment diagnostics differ')
    v = numeric(batch/'references/camera-58.npz')
    indices = np.linspace(0,len(v['pixels'])-1,24).astype(int)
    gates = r['native_reference_gates']
    m.require(set(gates)==({'L1'} if arm=='L1' else {'L0','L1'}),'Native gates missing')
    for light,gate in gates.items():
        z = numeric(root/f'native-reference-{light}.npz')
        np.testing.assert_array_equal(z['pixel_indices'],v['pixels'][indices])
        if light=='L1':
            np.testing.assert_array_equal(np.stack([z['coarse'],z['reference']]),v['components'][:,indices,0,2])
        else:
            accepted = numeric(p['L0']/'native-reference-gate.npz')
            for key in ('coarse','reference'):
                np.testing.assert_array_equal(z[key],accepted[key])
        replay = compatibility(z['native_draws'],z['reference'],abs(z['reference']-z['coarse']),
                               m.parent.POLICY['compatibility_absolute'],m.parent.POLICY['compatibility_relative'])
        m.require(gate['passed'] and replay['passed'],'Native compatibility replay failed')
    for step in m.STEPS:
        z = numeric(root/f'step-{step:05d}/illumination.npz')
        validate_map(z['linear_RGB'],z['known_linear_RGB'])
        np.testing.assert_array_equal(z['known_linear_RGB'],
            numeric(p['L0']/f'step-{step:05d}/illumination.npz')['known_linear_RGB'])
    return r


def training_history(root):
    rows = [json.loads(line) for line in (root/'training.jsonl').read_text().splitlines()]
    m.require([x['completed_updates'] for x in rows]==list(range(1,10001)) and
              np.isfinite([x['RGB_loss'] for x in rows]).all(),'Incomplete/nonfinite training trajectory')
    return rows


def concatenate(chunks):
    return {key:np.concatenate([c[key] for c in chunks]) for key in chunks[0]}


def broad_metrics(values):
    metrics = previous.summarize(values,np.ones(len(values['Q_receiving']),bool))
    metrics.update({key+'_RMSE':float(np.sqrt(values[key+'_squared'].mean()))
                    for key in ('RGB','diffuse','specular')})
    metrics['RGB_relative_L2'] = float(np.sqrt(values['RGB_squared'].sum()/values['RGB_reference_squared'].sum()))
    return metrics


def sensitivity_associations(root, data, roots, controls):
    from scipy.spatial import cKDTree
    r = m.read(root/'receipt.json')['sensitivity']
    # Exploratory alignment to a nearby scored fitting ray, separate from the
    # exact fixed physical points used for finite differences.
    for row in r:
        z = numeric(root/f"probe-{row['probe']}.npz")
        candidates = []
        for camera in row['cameras']:
            d = data[camera]
            distance,index = cKDTree(d['position']).query(z['position'])
            if distance<=.02 and d['normals'][index]@z['normal']>=np.cos(np.radians(10)):
                candidates.append((float(distance),camera,int(index)))
        row['recovery_association'] = None
        if candidates:
            distance,camera,index = min(candidates)
            d = data[camera]
            pixel = int(d['pixel_indices'][index])
            values = {}
            for arm in ALL:
                name = f'step-10000/camera-{camera}/materials.npz'
                m.check(roots[arm]/name,controls[arm]['outputs'][name])
                estimated,_ = previous.physical(numeric(roots[arm]/name),d)
                values[arm] = {key:float(estimated[key][index]) for key in
                               ('Q_receiving','major_error','minor_error','gap')}
            row['recovery_association'] = dict(camera=camera,pixel=pixel,distance=distance,errors=values)
    comparable = [row for row in r if row['recovery_association'] is not None]
    associations = {}
    from scipy.stats import rankdata
    for arm in ALL:
        x = rankdata([row['metrics'][arm]['nuisance_projected_tensor_singular_values'][-1] for row in comparable])
        y = rankdata([row['recovery_association']['errors'][arm]['Q_receiving'] for row in comparable])
        associations[arm] = dict(count=len(x),spearman=float(np.corrcoef(x,y)[0,1])
                                 if len(x)>1 and np.ptp(x)>0 and np.ptp(y)>0 else None)
    return dict(probes=r,descriptive_Q_associations=associations)


def lighting_summary():
    from experiments.bell_quadrature_e11e import midpoint_grid
    dirs,_ = midpoint_grid(256)
    # Pure analytic radiometry metadata: no BRDF, rendering, or visibility.
    dirs = np.concatenate([dirs,dirs*[1,1,-1]])
    result = {}
    for name, light in m.LIGHTS.items():
        x = np.broadcast_to(light['ambient'],dirs.shape).copy()
        for lobe in light['lobes']:
            x += np.maximum(dirs@lobe['axis'],0)[:,None]**lobe['power']*np.array(lobe['RGB'])
        mean = np.array(light['ambient']) + sum(np.array(r['RGB'])/(2*(r['power']+1)) for r in light['lobes'])
        result[name] = dict(exact_spherical_mean_RGB=mean.tolist(),integrated_RGB=(4*np.pi*mean).tolist(),
                            sampled_max_RGB=x.max(0).tolist(),ambient_RGB=light['ambient'])
    return result


def analyze(batch,f,args,p):
    out = batch/'analysis'
    out.mkdir()
    roots = dict(L0=p['L0'],**{arm:batch/arm for arm in m.ARMS})
    original = m.parent.freeze(m.ROOT/m.parent.FREEZE,m.G13_SHA)
    l0 = m.read(p['L0']/'recovery.json')
    control = m.parent.completed(p['L0'].parent,'K1-Oracle',original,l0['commit'],m.G13_SHA,l0['authorization_sha256'])
    controls = dict(L0=control,**{a:m.read(roots[a]/'recovery.json') for a in m.ARMS})
    _,data = m.parent.dataset(f,p,'oracle')
    replay = OrientationReplay()
    endpoint = endpoint_reader(replay)
    metrics,held_rows = {},{}
    held_rotated = {arm:[] for arm in ALL}
    for step in m.STEPS:
        groups = {arm:{split:[] for split in ('fitting','validation','held_out')} for arm in ALL}
        for camera,d in data.items():
            values = {}
            split = 'validation' if camera==58 else 'held_out' if camera in m.HELD else 'fitting'
            for arm,root in roots.items():
                name = f'step-{step:05d}/camera-{camera}/materials.npz'
                m.check(root/name,controls[arm]['outputs'][name])
                archived, rgb, target, _, _ = endpoint(root,step,camera,d)
                a = numeric(root/name)
                val,_ = previous.physical(a,d)
                val['orientation_receiving'] = archived['orientation_degrees']
                np.testing.assert_allclose(val['Q_receiving'],archived['Q_relative'],atol=2e-12,rtol=0)
                mask = a['hit_mask']
                if step==0:
                    for key in ('mx','my','kd','metallic','rotation','Q_world','linear_rgb'):
                        if arm=='L0':
                            values.setdefault('initial',{})[key]=a[key][mask]
                        else:
                            np.testing.assert_array_equal(a[key][mask],values['initial'][key])
                val.update(RGB_squared=((rgb-target)**2).mean(-1),RGB_reference_squared=(target**2).mean(-1),
                           diffuse_squared=((a['linear_diffuse'][mask]-d['linear_components'][:,0])**2).mean(-1),
                           specular_squared=((a['linear_specular'][mask]-d['linear_components'][:,1])**2).mean(-1))
                values[arm]=val
            common = np.logical_and.reduce([values[arm]['orientation_eligible'] for arm in ALL])
            for arm in ALL:
                v = values[arm]
                v.update(orientation_common_eligible=common,orientation_common_degrees=v['orientation_receiving'])
                groups[arm][split].append(v)
            if step==10000 and camera in m.HELD:
                truth = reference_view(batch/'references',d,camera)['components'][:,:,0]
                stored = numeric(batch/'held'/f'camera-{camera}.npz')
                unseen = numeric(p['relit']/f'camera-{camera}-relighting.npz')
                renders = dict(L0=unseen['oracle_recovered_components_coarse_fine'],
                               **{arm:stored['components'][:,:,i] for i,arm in enumerate(m.ARMS)})
                held_rows[str(camera)] = {}
                for arm in ALL:
                    delta = renders[arm]-truth
                    per_component = {name:score(truth[1,:,i],renders[arm][1,:,i],np.ones(len(common),bool),
                                                delta[1,:,i]-delta[0,:,i])
                                     for i,name in enumerate(m.relight.COMPONENTS)}
                    held_rotated[arm].append((truth,renders[arm]))
                    defined = len(common)+128**2-int(d['hit_mask'].sum())
                    held_rows[str(camera)][arm] = dict(L0=broad_metrics(values[arm]),L1=per_component,
                        known_raster=defined,undefined_foreground=128**2-defined,
                        L0_RMSE_with_known_background=float(np.sqrt(values[arm]['RGB_squared'].sum()/defined)),
                        L1_RMSE_with_known_background=float(np.sqrt(np.sum(delta[1,:,2]**2)/(3*defined))))
        metrics[str(step)] = {arm:{split:broad_metrics(concatenate(rows)) for split,rows in groups[arm].items()}
                              for arm in ALL}
    for arm in ALL:
        truth,rendered = [np.concatenate(x,axis=1) for x in zip(*held_rotated[arm])]
        delta = rendered-truth
        metrics['10000'][arm]['held_rotated_L2'] = {name:score(truth[1,:,i],rendered[1,:,i],
            np.ones(truth.shape[1],bool),delta[1,:,i]-delta[0,:,i]) for i,name in enumerate(m.relight.COMPONENTS)}
    histories = {arm:training_history(root) for arm,root in roots.items()}
    loss_scales = {}
    for arm, history in histories.items():
        loss_scales[arm] = {}
        for light in m.LIGHTS:
            excess = [row['RGB_loss']-FLOOR for row in history if row.get('illumination','L0')==light]
            if excess:
                loss_scales[arm][light] = dict(batches=len(excess),mean_first_100=float(np.mean(excess[:100])),
                                               mean_last_100=float(np.mean(excess[-100:])))
    summary = dict(status='verified_complete',protocol=m.PROTOCOL,primary_step=10000,
        metrics=metrics,held_per_camera=held_rows,support=f['support'],lighting=lighting_summary(),
        orientation_replay=replay.report(),sensitivity=sensitivity_associations(batch/'references',data,roots,controls),
        training_exposures=f['training_exposures'],exposure_replay=f['exposure_replay'],charbonnier_floor=float(FLOOR),above_floor_loss=loss_scales,
        reference_observations_to_generate=f['reference_observations_to_generate'],
        timings={arm:r['elapsed_seconds'] for arm,r in controls.items()},
        acquisition_timing={s:m.read(batch/s/'receipt.json')['elapsed_seconds'] for s in ('references','held')},
        estimators=dict(L0='paired eight-draw native, archived independent targets',
                        L1='same FP64 independent quadrature across three endpoints'),
        uncertainty='Contrast coarse-to-fine agreement and native compatibility errors do not bound absolute integration bias.')
    m.write(out/'summary.json',summary)
    trajectories(out,metrics,histories)
    m.write(out/'artifact-manifest.json',dict(commit=args.commit,freeze_sha256=args.freeze_sha256,
        authorization_sha256=args.authorization_sha256,native={s:m.item(batch/s/'receipt.json')
            for s in ('references','held')},controls={arm:m.item(root/'recovery.json') for arm,root in roots.items()},
        files={x.name:m.item(x) for x in sorted(out.iterdir())}))
    m.require(sum(x.stat().st_size for x in batch.rglob('*') if x.is_file())<f['resources']['batch_output_bytes'],
              'Whole Gate 15 batch output cap reached')
    print(out/'summary.json')


def trajectories(out,metrics,histories):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,ax = plt.subplots(1,3,figsize=(11,3.4),layout='constrained')
    for arm,history in histories.items():
        losses = np.array([x['RGB_loss']-FLOOR for x in history])
        lights = np.array([x.get('illumination','L0') for x in history])
        for light,style in (('L0','-'),('L1','--')):
            steps = np.flatnonzero(lights==light)
            if len(steps):
                chunks = np.array_split(steps,50)
                ax[0].plot([x[-1]+1 for x in chunks],[losses[x].mean() for x in chunks],style,label=f'{arm} on {light}')
        for axis,key in zip(ax[1:],('median','p95')):
            axis.plot(m.STEPS,[metrics[str(s)][arm]['held_out']['Q_receiving'][key] for s in m.STEPS],
                      marker='o',label=arm)
    for axis,title in zip(ax,('Training RGB loss above floor','Held-out median relative Q error','Held-out p95 relative Q error')):
        axis.set(title=title,xlabel='Completed updates')
        axis.legend(fontsize=8)
    fig.savefig(out/'trajectories.pdf')
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('analyze',*(f'verify-{p}' for p in m.PHASES)))
    for flag in ('commit','freeze-sha256','authorization-sha256'):
        cli.add_argument('--'+flag,required=True)
    args = cli.parse_args()
    f = m.freeze(args.freeze_sha256)
    batch = Path(f['host_output'])
    m.require(m.read(batch/'authorization.json')==m.authorization(f,args.commit,args.freeze_sha256)
              and m.digest(batch/'authorization.json')==args.authorization_sha256
              and m.digest(batch/'freeze.json')==args.freeze_sha256
              and (batch/'image-id.txt').read_text().strip()==f['image'],'Gate 15 batch identity differs')
    p = m.paths(f)
    control = m.verified_control(f,p)
    if args.action=='analyze':
        analyze(batch,f,args,p)
    else:
        phase = args.action.removeprefix('verify-')
        if phase in m.ARMS:
            verify_training(batch,f,args,phase,control,p)
        else:
            verify_captures(batch,f,args,p,phase)
        print(f'Gate 15 {phase} verified')


if __name__=='__main__':
    main()
