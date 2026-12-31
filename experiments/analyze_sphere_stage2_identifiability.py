"""File-only admission and scoring for the Sphere Stage-II 2x2 diagnostic."""
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from benchmarks import bell_practical_joint_gate23 as m
from benchmarks.donut_relighting_gate6_v1 import physical_axes, tensor_from_axes
from experiments import analyze_sphere_stage2_joint as metrics
from experiments import sphere_stage2_hdr_quadrature as q
from experiments import sphere_stage2_identifiability as plan
from experiments import train_sphere_stage2_identifiability as training
from experiments.analyze_sphere_stage2_reference import lookup_numpy
from experiments.bell_joint_held_gate20 import numeric_state_hash
from experiments.run_sphere_stage2_identifiability import (aligned_tests, author_gate_history, authored, context,
    probe_panel, selected, sensitivity, training_plan)
from infrastructure.signatures import require

g = plan.g
STEPS = (0,2000,4000,6000,8000,10000)


def completed(root, phase, exit_code='0'):
    require((root/f'{phase}-exit-code.txt').read_text().strip() == exit_code
            and (root/f'{phase}-container-absent.txt').read_text().strip() == 'absent',
            'Missing native completion/cleanup: '+phase)


def verify_render(f,args,root,phase):
    folder = root/phase
    r = g.read(folder/'receipt.json')
    authored_stop = (phase == 'reference' and r['status'] == 'failed'
                     and r.get('error') == 'SignatureError: '+plan.NATIVE_AUTHORED_ERROR)
    completed(root,phase,'1' if authored_stop else '0')
    require(all(r.get(k)==v for k,v in context(args).items()) and r['phase']==phase
            and (r['status']=='complete' or authored_stop)
            and r['updates']==r['checkpoint_reads']==0, 'Detached native render receipt')
    require(set(r['outputs'])=={p.relative_to(folder).as_posix() for p in folder.rglob('*.npz')},
            'Unreported native numeric outputs')

    def load(name):
        return m.numeric(g.check(folder/name,r['outputs'][name]))

    pre = phase == 'reference'
    panel = Path(f['panel']['path'])
    archive = f['panel']['archive']
    cases = {}
    if pre:
        probe = probe_panel(panel,f)
        ids = probe['pixel_indices']
        cases['authored'] = (ids,('original',))
        if not authored_stop:
            for name in plan.PERTURBATIONS:
                cases[name+'-plus'] = (ids,('original',))
                if name != 'green':
                    cases[name+'-minus'] = (ids,('original',))
            cases.update({f'fit-{c}': (selected(panel,f,c)['pixel_indices'],('original',))
                          for c in plan.TRAINING_CAMERAS})
    else:
        for c in plan.pair.HELD:
            name = f'N-A/held/view-{c}.npz'
            view = m.numeric(g.check(Path(archive['held_root'])/name,archive['held_files'][name]))
            cases.update({f'{a}-{c}': (view['pixel_indices'],plan.ROLES if l=='learned' else plan.ROLES[1:])
                          for a,(_,l) in plan.ARMS.items()})
    require(set(r['runs']) == set(cases), 'Incomplete held/reference case inventory')
    directions = lights = 0
    states = {}
    for name,(pixels,roles) in cases.items():
        entry = r['runs'][name]
        require(entry['roles'] == list(roles), 'Integration route mismatch')
        captures = [load(key) for key in entry['captures']]
        state,gates = q.replay(pixels,captures)
        saved = load(f'states/{name}.npz')
        for k,value in state.items():
            np.testing.assert_array_equal(value,saved[k])
        compare_nested(entry['gates'],gates)
        states[name] = saved
        work = sum(8*len(z['rows'])*(int(z['end'])-int(z['begin'])) for z in captures)
        directions += work
        lights += work*len(roles)
    calls = shadow = predictors = 0
    if pre:
        record = r['validation']['aligned']
        row = np.array([int((probe['normals']*probe['outgoing']).sum(1).argmin())])
        require(record['row']==int(row[0]),'Wrong aligned witness')
        prior = None
        for height in f['quadrature']['aligned_heights']:
            z = load(f'aligned-{height}.npz')
            np.testing.assert_array_equal(z['pixels'],ids[row])
            directions += 2*height**2
            lights += 2*height**2
            if prior is not None:
                gates = aligned_tests(z['components'],prior,states['authored']['components'][1,row])
                if all(x['passed'] for x in gates):
                    require(height==record['height'],'Aligned replay used a different resolution')
                    compare_nested(record['gates'],gates)
                    break
            prior = z['components']
        else:
            raise ValueError('Aligned witness failed file-only verification')
        draws = load('native-authored.npz')
        policy = f['quadrature']['native_authored']
        cumulative = author_gate_history(draws,states['authored'],policy)
        native = cumulative[str(policy['draws'])]
        compare_nested(r['validation']['native_cumulative'],cumulative)
        compare_nested(r['validation']['native'],native)
        require(native['RGB']['passed'] != authored_stop,'Native authored verification verdict differs')
        calls = len(draws['components'])
        shadow = calls*24*1536
        require(calls==f['limits']['native_compatibility_calls']
                and shadow==f['limits']['native_compatibility_shadow_slots'], 'Native authored work limit differs')
        if not authored_stop:
            tests = sensitivity(states['authored'],states)
            require(tests['passed'],'Pretraining sensitivity not resolved')
            compare_nested(r['validation']['sensitivity'],tests)
    else:
        for name,(ids,_) in cases.items():
            np.testing.assert_array_equal(ids,load(f'material/{name}.npz')['pixel_indices'])
            predictors += len(ids)
        require(set(r['validation']) == {a for a,(_,l) in plan.ARMS.items() if l=='learned'}
                and all(x['passed'] and x['maximum_absolute']<=2e-5 and x['relative_L2']<=2e-6
                        for x in r['validation'].values()),'Reloaded native map failed')
    require(r['counters']==dict(directions=directions,light_direction_slots=lights,shader_calls=calls,
                                shadow_slots=shadow,predictors=predictors),'Native integration work differs')
    return r,states


def compare_nested(expected, actual):
    if isinstance(expected, dict):
        require(expected.keys()==actual.keys(),'Numeric diagnostic keys differ')
        for key, value in expected.items():
            compare_nested(value,actual[key])
    elif isinstance(expected,list):
        require(len(expected)==len(actual),'Numeric diagnostic array length differs')
        for x,y in zip(expected,actual):
            compare_nested(x,y)
    elif isinstance(expected,float):
        np.testing.assert_allclose(actual,expected,rtol=2e-10,atol=1e-13)
    else:
        require(expected==actual,'Numeric diagnostic verdict differs')


def admit_reference(f,args,root):
    r,states = verify_render(f,args,root,'reference')
    ref = g.item(root/'reference/receipt.json')
    policy = f['quadrature']['native_authored']
    admitted = r['validation']['native']['RGB']['passed']
    g.write(root/'authored-compatibility.json',dict(context(args),reference_receipt=ref,
        admission_draws=policy['draws'],admitted=admitted,policy=policy,
        cumulative=r['validation']['native_cumulative']))
    if not admitted:
        return
    public_root = root/'compatibility'
    public_root.mkdir()
    public = dict(context(args), reference_receipt=ref, gate=r['validation']['native']['RGB'],
                  sensitivity_passed=True, aligned_passed=True)
    g.write(public_root/'public-admission.json',public)
    g.write(public_root/'public-identity.json',g.item(public_root/'public-admission.json'))
    panel = Path(f['panel']['path'])
    for source in ('beckmann','cycles'):
        destination = root/'data'/source
        for name in ('fitting','evaluation','rgb','initial'):
            (destination/name).mkdir(parents=True)
        for name in ('geometry.npz','initial/base.json','initial/ambient.json'):
            copyfile(g.check(panel/name,f['panel']['files'][name]),destination/name)
            g.check(destination/name,f['panel']['files'][name])
        for c in plan.TRAINING_CAMERAS:
            view = selected(panel,f,c)
            ids = view['pixel_indices']
            if source == 'beckmann':
                capture = states[f'fit-{c}']
                np.testing.assert_array_equal(ids,capture['pixels'])
                view['linear_rgb'] = capture['components'][1,:,0,2]
            raster = np.zeros((270,270,3),dtype=np.float64)
            raster.reshape(-1,3)[ids] = view['linear_rgb']
            folder = 'fitting' if c in plan.pair.FIT else 'evaluation'
            np.savez_compressed(destination/folder/f'{c}.npz',**view)
            np.save(destination/'rgb'/f'{c}.npy',raster,allow_pickle=False)
        files = {p.relative_to(destination).as_posix():g.item(p) for p in destination.rglob('*') if p.is_file()}
        g.write(destination/'admission.json',dict(context(args),source=source,files=files,reference_receipt=ref))


def verify_training(f,args,root,arm):
    completed(root,arm)
    folder = root/arm/m.ARM
    r = g.read(folder/'recovery.json')
    source,light = plan.ARMS[arm]
    binding = training_plan(f,args,arm,root/'data'/source,root/'compatibility')
    require(all(r.get(k)==v for k,v in context(args).items()) and r['geometry']==arm
            and r['receiving_arm']==arm and r['benchmark_sha256']==binding['dataset_sha256']
            and r['status']=='complete' and r['cleanup_verified'] and r['scientific_work_complete']
            and r['optimizer_returns']==10000 and r['initial']==f['ambient_initial']
            and r['historical_arm_initial_parity_verified'] and r['counters']==f['training_work']
            and r['policy']==m.original.g13.POLICY and r['diffuse_white_in_objective']
            and r['indirect_illumination']=='identically zero' and r['backend']==f['backend']
            and r['physical_tensor_admission']['passed'] and r['paired_initial_gate']['passed']
            and r['native_reference_gate']==binding['public_admission']['gate'], 'Unadmitted training')
    expected = training.FIXED_DESCRIPTION if light=='fixed' else 'original A directional outer_light MLP'
    witness = r['fixed_light_witnesses' if light=='fixed' else 'learned_light_witnesses']
    require(r['effective_lighting']==expected and r['trainable_parameters']['outer_light']==(0 if light=='fixed' else 151814)
            and r['trainable_parameters']['inner_light']==0 and [x['step'] for x in witness]==list(STEPS)
            and all(x['outer_adam_updates']==(0 if light=='fixed' else x['step']) and x['inner_adam_states']==0
                    for x in witness), 'Training light dispatch does not match its arm')
    require([x['step'] for x in r['saved_endpoints']]==list(STEPS)
            and sorted(p.name for p in folder.glob('checkpoint-*.pth'))==[f'checkpoint-{s:05d}.pth' for s in STEPS[1:]],
            'Owned checkpoint lifecycle differs')
    require(set(r['outputs'])=={p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()
                                and p.name not in ('recovery.json','progress.json')}, 'Training output inventory differs')
    for name,item in r['outputs'].items():
        g.check(folder/name,item)
    require(g.digest(folder/'photometric-indices.u32le')==f['panel']['index_sha256'],'Photometric stream differs')
    rows = [json.loads(x) for x in (folder/'training.jsonl').read_text().splitlines()]
    require([x['completed_updates'] for x in rows]==list(range(1,10001))
            and sum('gradient_interactions' in x for x in rows)==6,'Incomplete optimizer history')
    if light=='fixed':
        require(all(x['gradient_groups']['outer_light']==0 for x in rows)
                and all(x['gradient_interactions']['terms']['diffuse_white']['gradient_l2']==0
                        for x in rows if 'gradient_interactions' in x), 'Fixed-light gradients detected')
    for name in ('sampling-tapes.jsonl','gaussian-tapes.jsonl'):
        records = [json.loads(x) for x in (folder/name).read_text().splitlines()]
        require([x['step'] for x in records]==list(range(10000)), 'Proposal ledger incomplete')
    if arm=='B-K':
        from experiments.sphere_stage2_identifiability_replay import prefix_check

        prefix_check(f,folder,corrected=True)
    state = m.numeric(folder/'step-10000/material-state.npz')
    require(numeric_state_hash(state)==r['endpoint_numeric_state_sha256'], 'Detached numeric material state')
    if light=='learned':
        require(numeric_state_hash(m.numeric(folder/'step-10000/outer-light-state.npz'))==witness[-1]['outer_sha256'],
                'Detached numeric light parameters')
    else:
        outer = {k.removeprefix('outer_light.'):v for k,v in state.items() if k.startswith('outer_light.')}
        require(numeric_state_hash(outer)==witness[-1]['outer_sha256'],'Detached pinned light state')
    return r


def publish_endpoint(args,root,arm,r):
    """Only numeric endpoint files enter the held worker."""
    source = root/arm/m.ARM
    endpoint = root/'endpoints'/arm
    (endpoint/'step-10000').mkdir(parents=True)
    for name in ('step-10000/material-state.npz','step-10000/illumination.npz'):
        copyfile(g.check(source/name,r['outputs'][name]),endpoint/name)
    copyfile(source/'recovery.json',endpoint/'recovery.json')
    g.write(endpoint/'admitted.json',dict(context(args),arm=arm,receipt=g.item(endpoint/'recovery.json')))


def distribution(a):
    if not len(a):
        return dict(n=0,mean=None,median=None,p95=None,p99=None)
    median,p95,p99 = np.percentile(a,[50,95,99])
    return dict(n=len(a),mean=float(a.mean()),median=float(median),p95=float(p95),p99=float(p99))


def physical(view,z):
    truth = authored(view)
    Q = tensor_from_axes(truth['widths_major_minor'],truth['axis'], view['normals'])
    w = z['widths_major_minor']
    u = truth['widths_major_minor']
    gap = (w[:,0]**2-w[:,1]**2)/(w[:,0]**2+w[:,1]**2)
    angle = np.degrees(np.arccos(np.clip(abs(np.sum(z['axis']*truth['axis'],axis=1)),0,1)))
    return dict(
        relative_Q=np.linalg.norm(z['Q_world']-Q,axis=(1,2))/np.linalg.norm(Q,axis=(1,2)),
        major=w[:,0], minor=w[:,1], major_bias=w[:,0]-u[:,0], minor_bias=w[:,1]-u[:,1],
        ratio=w[:,0]/w[:,1], gap=gap, orientation=angle, eligible=gap>=.1,
        major_saturated=w[:,0]>=.995, minor_saturated=w[:,1]<=.045,
        color=z['color']-truth['color'], metallic=z['metallic'][:,0]-truth['metallic'][:,0])


def physical_summary(d,common):
    return dict(**{k:distribution(d[k]) for k in ('relative_Q','major','minor','major_bias','minor_bias','ratio','gap','metallic')},
                eligible=int(d['eligible'].sum()), orientation=distribution(d['orientation'][d['eligible']]),
                common_orientation=distribution(d['orientation'][common]),
                major_saturated=int(d['major_saturated'].sum()),minor_saturated=int(d['minor_saturated'].sum()),
                joint_saturated=int((d['major_saturated']&d['minor_saturated']).sum()),
                color_bias=d['color'].mean(0).tolist(), color_MAE=abs(d['color']).mean(0).tolist())


def illumination(folder, step, hdr):
    z = m.numeric(folder/f'step-{step:05d}/illumination.npz')
    x = z['linear_RGB'].astype(np.float64)
    y = lookup_numpy(hdr,z['directions'].astype('f4').astype('f8'))
    weight = np.sin((np.arange(128)+.5)*np.pi/128)[:,None,None]
    denom = np.sum(weight*y*y)
    gain = np.sum(weight*x*y)/max(np.sum(weight*x*x),1e-15)
    return dict(raw_relative_L2=float(np.sqrt(np.sum(weight*(x-y)**2)/denom)),
                aligned_relative_L2=float(np.sqrt(np.sum(weight*(gain*x-y)**2)/denom)),gain=float(gain),
                mean_RGB=(np.sum(x*weight,axis=(0,1))/(256*weight.sum())).tolist())


def trajectory(f,folder,hdr):
    c = plan.pair.VAL[0]
    view = selected(Path(f['panel']['path']),f,c)
    ids = view['pixel_indices']
    output = []
    for s in STEPS:
        directory = folder/f'step-{s:05d}'
        arrays = m.numeric(directory/f'camera-{c}'/'materials.npz')
        Q = arrays['Q_tensor_direct'].reshape(-1,3,3)[ids]
        w,axis,_ = physical_axes(Q,view['normals'])
        z = dict(Q_world=Q,axis=axis,widths_major_minor=w,
                 color=arrays['kd'].reshape(-1,3)[ids],metallic=arrays['metallic'].reshape(-1,1)[ids])
        d = physical(view,z)
        output.append(dict(step=s,physical=physical_summary(d,d['eligible']),illumination=illumination(folder,s,hdr),
                           native=g.read(directory/'metrics.json')[str(c)]))
    return output


def compare_routes(pred, truth, cycle, qualified):
    original, rotated = np.moveaxis(truth,1,0)
    estimated, fixed, novel = np.moveaxis(pred,1,0)
    routes = dict(estimated_vs_Beckmann=(estimated,original),original_vs_Beckmann=(fixed,original),
                  novel_vs_Beckmann=(novel,rotated))
    if cycle is not None:
        A,B = np.moveaxis(cycle[qualified],1,0)
        routes.update(estimated_vs_Cycles=(estimated[qualified],A),
                      original_vs_Cycles=(fixed[qualified],A),novel_vs_Cycles=(novel[qualified],B))
    scores = {name:metrics.component_errors(x,y) for name,(x,y) in routes.items()}
    interaction = {name:metrics.interactions(np.zeros_like(fixed[:,i]),fixed[:,i]-original[:,i],estimated[:,i]-fixed[:,i])
                   for i,name in enumerate(plan.COMPONENTS)}
    for (name,(x,y)) in routes.items():
        d = x-y
        scores[name]['diffuse_specular_twice_inner_product'] = float(2*np.sum(d[:,0]*d[:,1]))
    result = dict(routes=scores,material_light=interaction)
    if cycle is not None:
        result['transport_material_light_vs_Cycles'] = {name:metrics.interactions(
            original[qualified,i]-cycle[qualified,0,i],fixed[qualified,i]-original[qualified,i],
            estimated[qualified,i]-fixed[qualified,i]) for i,name in enumerate(plan.COMPONENTS)}
    return result


def contrasts(a):
    return dict(learned_effect_B=a['B-L']-a['B-K'], learned_effect_C=a['C-L']-a['C-K'],
                observation_effect_fixed=a['C-K']-a['B-K'], observation_effect_learned=a['C-L']-a['B-L'],
                interaction=(a['C-L']-a['C-K'])-(a['B-L']-a['B-K']))


def held_analysis(f,args,root):
    receipts = {a:verify_training(f,args,root,a) for a in plan.ARMS}
    for name in ('photometric-indices.u32le','sampling-tapes.jsonl','gaussian-tapes.jsonl'):
        require(len({r['outputs'][name]['sha256'] for r in receipts.values()})==1,
                'Matched random input ledgers diverged: '+name)
    report,states = verify_render(f,args,root,'held')
    from experiments.sphere_stage2_identifiability_replay import prefix_check

    provenance = dict(context(args),held_receipt=g.item(root/'held/receipt.json'),
        reference_receipt=g.item(root/'reference/receipt.json'),
        original_B_K_replay=g.item(root/'replay-verification.json'),
        corrected_B_K_witness=prefix_check(f,root/'B-K'/m.ARM,corrected=True),
        authored_compatibility=g.item(root/'authored-compatibility.json'),held_counters=report['counters'])
    score_held(f,root,root,receipts,states,
               lambda key:m.numeric(g.check(root/'held'/key,report['outputs'][key])),provenance)


def score_held(f,training_root,output,receipts,states,material,provenance):
    archive = f['panel']['archive']
    original = Path(archive['held_root'])
    analysis = Path(archive['hdr']['path']).parent
    seal = g.read(g.check(analysis/'seal.json',archive['reference_seal']))
    hdr = np.load(g.check(Path(archive['hdr']['path']),archive['hdr']['identity']),allow_pickle=False)
    arm_values = {a:[] for a in plan.ARMS}
    per_camera = {a:{} for a in plan.ARMS}
    draws = {a:[] for a in plan.ARMS}
    targets, scene, masks = [], [], []
    coverage = {}
    for c in plan.pair.HELD:
        def sealed(prefix):
            name = f'N-A/held/{prefix}-{c}.npz'
            return m.numeric(g.check(original/name,archive['held_files'][name]))
        view = sealed('view')
        truth = sealed('oracle')
        ids = view['pixel_indices']
        np.testing.assert_array_equal(truth['pixels'],ids)
        truth = truth['components'][1]
        cyc = m.numeric(g.check(analysis/f'held-truth/{c}.npz',seal['held_numeric'][f'{c}.npz']))
        ix = np.searchsorted(cyc['pixel_indices'],ids)
        np.testing.assert_array_equal(cyc['pixel_indices'][ix],ids)
        valid = cyc['original_foreground'][ix]&cyc['rotated_foreground'][ix]
        cycle = np.stack([cyc[k][ix] for k in ('original_components','rotated_components')],axis=1)
        targets.append(truth)
        scene.append(cycle)
        masks.append(valid)
        coverage[str(c)] = dict(oracle_tangent_and_facing=len(ids), common_Cycles_foreground=int(valid.sum()),
                                original_Cycles_foreground=int(cyc['original_foreground'].sum()),
                                rotated_Cycles_foreground=int(cyc['rotated_foreground'].sum()), lattice=len(cyc['pixel_indices']))
        d = {}
        for a,(_,light) in plan.ARMS.items():
            key = f'material/{a}-{c}.npz'
            z = material(key)
            d[a] = physical(view,z)
            arm_values[a].append(d[a])
            predictions = states[f'{a}-{c}']['components'][1]
            if light=='fixed':
                predictions = np.concatenate((predictions[:,:1],predictions),axis=1)
            draws[a].append(predictions)
        common = np.logical_and.reduce([x['eligible'] for x in d.values()])
        for a in plan.ARMS:
            per_camera[a][str(c)] = dict(physical=physical_summary(d[a],common),
                rendering=compare_routes(draws[a][-1],truth,cycle,valid))

    target,cycle,valid = (np.concatenate(x) for x in (targets,scene,masks))
    d = {a:{k:np.concatenate([v[k] for v in values]) for k in values[0]} for a,values in arm_values.items()}
    eligible = np.logical_and.reduce([v['eligible'] for v in d.values()])
    result = {}
    for a in plan.ARMS:
        folder = training_root/a/m.ARM
        result[a] = dict(physical=physical_summary(d[a],eligible),
                         rendering=compare_routes(np.concatenate(draws[a]),target,cycle,valid),
                         trajectory=trajectory(f,folder,hdr), per_camera=per_camera[a],
                         seconds=receipts[a]['elapsed_seconds'],resources=receipts[a]['resources'])
    keys = {
        'Q_median':lambda r:r['physical']['relative_Q']['median'],
        'Q_p95':lambda r:r['physical']['relative_Q']['p95'],
        'joint_saturation_fraction':lambda r:r['physical']['joint_saturated']/len(target),
        'rotated_Beckmann_RMSE':lambda r:r['rendering']['routes']['novel_vs_Beckmann']['RGB']['RMSE'],
        'raw_light_relative_L2':lambda r:r['trajectory'][-1]['illumination']['raw_relative_L2'],
    }
    effects = {k:contrasts({a:fun(r) for a,r in result.items()}) for k,fun in keys.items()}
    g.write(output/'summary.json',dict(provenance,arms=result,contrasts=effects,coverage=coverage,
        fitting_observations=f['panel']['fitting_observations'],validation=f['quadrature'],
        Cycles_minus_Beckmann=metrics.component_errors(cycle[valid,0],target[valid,0])))
    plot(output,result)

    lines = ['# Sphere Stage-II material–illumination identifiability','',
             f'All four histories completed 10,000 updates. The shared fitting panel has {f["panel"]["fitting_observations"]:,} observations. '
             f'The independent held comparison has {len(target):,} Oracle observations and {int(valid.sum()):,} on common Cycles support.',
             '', '| Arm | Relative Q median | Joint saturation | Original HDR RGB RMSE | Novel HDR RGB RMSE | Aligned light relative L2 |',
             '|---|---:|---:|---:|---:|---:|']
    for a,r in result.items():
        ph = r['physical']
        routes = r['rendering']['routes']
        lines.append(f"| {a} | {ph['relative_Q']['median']:.5f} | {ph['joint_saturated']}/{len(target)} | "
                     f"{routes['original_vs_Beckmann']['RGB']['RMSE']:.5f} | {routes['novel_vs_Beckmann']['RGB']['RMSE']:.5f} | "
                     f"{r['trajectory'][-1]['illumination']['aligned_relative_L2']:.5f} |")
    lines += ['', 'Differences are signed changes from the indicated control. Positive Q or RMSE changes indicate worse recovery.',
              '', '| Endpoint | Learning under Beckmann | Learning under Cycles | Cycles with fixed HDR | Cycles with learned light | Interaction |',
              '|---|---:|---:|---:|---:|---:|']
    for k,x in effects.items():
        lines.append('| '+k+' | '+' | '.join(f'{v:+.6f}' for v in x.values())+' |')
    lines += ['', 'The Beckmann targets use the authored numeric roughness, director, color and metallicity. Cycles uses GGX, a finite source and indirect transport. '
              'The Cycles contrast measures the combined target mismatch. The known-light and learned-light contrasts retain the original optimizer and regularizers. '
              'The fixed-light diffuse-white term has zero material gradient.',
              '', 'Negative material–light cross terms indicate cancellation along the fixed substitution order. A good reconstruction alone does not identify the material field.',
              '', '[Numerical summaries](summary.json) · [Width trajectories and held relighting](comparison.png)']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')


def plot(root,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1,3,figsize=(11,3),layout='constrained')
    for a,r in result.items():
        hist = r['trajectory']
        for i,key in enumerate(('major','minor')):
            ax[i].plot([v['step'] for v in hist],[v['physical'][key]['median'] for v in hist],label=a,marker='.')
        route = r['rendering']['routes']
        ax[2].plot([0,1],[route[k]['RGB']['RMSE'] for k in ('original_vs_Beckmann','novel_vs_Beckmann')],
                   label=a,marker='o')
    for i,key in enumerate(('Major width','Minor width')):
        ax[i].set(xlabel='Completed updates',ylabel=key)
    ax[0].legend(fontsize=8)
    ax[2].set(xticks=[0,1],xticklabels=['HDR','Rotated HDR'],ylabel='Held linear RGB RMSE')
    fig.savefig(root/'comparison.png',dpi=200)
    plt.close(fig)


def dispatch(f,args,root):
    if args.phase=='verify-reference':
        admit_reference(f,args,root)
    elif args.phase=='verify-train':
        r = verify_training(f,args,root,args.arm)
        publish_endpoint(args,root,args.arm,r)
    else:
        held_analysis(f,args,root)


def archived_transport(panel):
    """Separate saved Cycles indirect passes without rerendering or changing support."""
    from experiments.prepare_sphere_stage2_transfer import linear_rgb

    a = panel['archive']
    analysis = Path(a['hdr']['path']).parent
    seal = g.read(g.check(analysis/'seal.json',a['reference_seal']))
    ref = Path(a['original_reference_root'])
    records = {(v['camera'],v['light'],v['seed']):v for v in map(json.loads,
               g.check(ref/'receipt.jsonl',seal['receipt']).read_text().splitlines())}
    output = {}
    names = ['diffuse_color','glossy_color','diffuse_direct','glossy_direct','diffuse_indirect','glossy_indirect']
    for j, light in enumerate(('original','rotated')):
        direct_all, indirect_all, scene_all, target_all = [], [], [], []
        used = {}
        for c in plan.pair.HELD:
            key = f'N-A/held/oracle-{c}.npz'
            oracle = m.numeric(g.check(Path(a['held_root'])/key,a['held_files'][key]))
            cyc = m.numeric(g.check(analysis/f'held-truth/{c}.npz',seal['held_numeric'][f'{c}.npz']))
            ix = np.searchsorted(cyc['pixel_indices'],oracle['pixels'])
            np.testing.assert_array_equal(cyc['pixel_indices'][ix],oracle['pixels'])
            safe = cyc['original_foreground'][ix]&cyc['rotated_foreground'][ix]
            rows,cols = np.divmod(oracle['pixels'][safe],270)
            files = records[c,light,0]['files']
            values = {}
            for name in names:
                key = f'{name}-{c:04}.exr'
                p = g.check(ref/light/'0'/f'{c:04}'/key,files[key])
                values[name] = linear_rgb(p)[4*rows+1,4*cols+1].astype(np.float64)
                used[str(p.relative_to(ref))] = files[key]
            def split(kind):
                d = values['diffuse_color']*values['diffuse_'+kind]
                s = values['glossy_color']*values['glossy_'+kind]
                return np.stack((d,s,d+s),axis=1)
            direct_all.append(split('direct'))
            indirect_all.append(split('indirect'))
            scene_all.append(cyc[light+'_components'][ix][safe])
            target_all.append(oracle['components'][1,safe,j])
        direct,indirect,cycle,target = map(np.concatenate,(direct_all,indirect_all,scene_all,target_all))
        output[light] = dict(points=len(direct), bound_files=used,
            Cycles_indirect=metrics.component_errors(indirect,np.zeros_like(indirect)),
            Cycles_direct_minus_Beckmann_HDR=metrics.component_errors(direct,target),
            Cycles_pass_closure=metrics.component_errors(direct+indirect,cycle),
            residual_decomposition={name:metrics.interactions(cycle[:,i]-direct[:,i]-indirect[:,i],
                                            direct[:,i]-target[:,i],indirect[:,i])
                                    for i,name in enumerate(plan.COMPONENTS)})
    return output
