"""Verify Gate 35 and compare both isolated contrasts on their pairwise scan supports."""
import inspect
from pathlib import Path

import numpy as np

from benchmarks.bell_nero_gate29 import check, item, read, write
from experiments import analyze_bear_full_endpoint_gate34 as full
from experiments import analyze_bear_screen_gate34 as screen
from experiments import bear_regularization_gate35 as gate
from experiments import bear_regularization_gate35_train as train
from experiments.bell_tensor_gate16_v2 import replace
from infrastructure.signatures import require

SCORED = ('original', *train.ARMS)
METHODS = (*SCORED, 'gate31')
PAIRS = {'A_C_common': ('original','strong'), 'A_D_common': ('original','zero')}


def compiled(fn, replacements=(), **bindings):
    source = replace(inspect.getsource(fn), replacements)
    ns = dict(fn.__globals__, **bindings)
    exec(compile(source,'gate35-'+fn.__name__,'exec'),ns)
    return ns[fn.__name__]


def snapshot_series(root, g):
    rows = {}
    require(tuple(sorted(map(int,g['snapshots'])))==train.prefix.SNAPSHOTS,'Detached snapshot chronology')
    for step,v in g['snapshots'].items():
        with np.load(check(root/f'snapshot-{int(step):04d}.npz',v['identity']),allow_pickle=False) as z:
            sdf = z['raw_SDF']
            require(sdf.shape==(train.prefix.GRID,)*3 and np.isfinite(sdf).all(),'Invalid coarse field')
            mask = z['target_mask'].astype(bool)
            rows[step] = dict(negative_grid_nodes=int((sdf<0).sum()), grid_nodes=int(sdf.size),
                vertices=len(z['voxel_vertices']), faces=len(z['voxel_faces']),
                fg_opacity_on_foreground=full.summary(z['fg_acc'][mask]),
                fg_opacity_on_background=full.summary(z['fg_acc'][~mask]),
                opacity_on_background=full.summary(z['acc'][~mask]))
    return rows


def diagnostic_evidence(f, root, g, arm, control):
    factors = train.ARMS[arm]
    require(g['initial_mask']==.1 and g['stability']==factors['stability'] and g['inner_normalization']=='original'
            and g['optimized_curvature']==factors['curvature'] and g['initial_agreement']==train.settings_matches(g,control,arm)
            and all(g['initial_agreement'].values())
            and g['prefix_gate']==train.prefix_gate(g,f['control']), 'Detached Gate 35 scientific binding')
    probes = g['probes']
    curvature, late = g['curvature_forward'], g['late_probes']
    require([r['step'] for r in probes]==list(train.prefix.PROBES)
            and [r['step'] for r in curvature]==list(train.CURVATURE_STEPS)
            and [r['step'] for r in late]==list(train.LATE), 'Detached Gate 35 probe chronology')
    used = dict(curvature_sample_slots=sum(r['samples'] for r in curvature),
                excluded_reverse_sweeps=sum(r['terms']['curvature'].get('excluded_raw_reverse_sweeps',0) for r in probes),
                late_reverse_sweeps=sum(r['reverse_sweeps'] for r in late))
    cap = f['diagnostics']['per_arm'][arm]
    require(g['diagnostic_work']==used and all(0<=v<=cap[k] for k,v in used.items())
            and used['excluded_reverse_sweeps']==g['raw_curvature_reverse_sweeps']
            and sum(r['additional_reverse_sweeps'] for r in probes)==g['prefix_work']['diagnostic_reverse_sweeps'],
            'Detached Gate 35 diagnostic work')
    terms = set(train.legacy.TERM_ORDER) - ({'curvature'} if factors['curvature']==0. else set())
    for row in probes:
        curve = row['terms']['curvature']
        require(row['passed'] and set(row['objective_gradient_terms'])==terms
                and curve['weight']==factors['curvature']
                and (factors['curvature']!=0. or curve['weighted_gradient_norm']==curve['weighted_loss']==0.),
                'Detached optimized curvature contribution')
    for row in late:
        curve = row['terms']['curvature']
        require(curve['weight']==factors['curvature']
                and (factors['curvature']!=0. or curve['weighted_gradient_norm']==curve['weighted_loss']==0.),
                'Detached late optimized curvature contribution')
    for row in curvature:
        require(row['samples']==row['near']+row['off']
                ==row['locally_gradient_eligible']+row['high_saturation']+row['low_saturation']
                and row['locally_gradient_eligible']==row['near_eligible']+row['off_eligible']
                and 0<=row['samples']<=train.SLOTS,'Invalid clamp census')
    stability = train.screen.full.load_ledger(root/train.legacy.LEDGER)
    require(all(r['weight']==train.prefix.stability_weight(r['step'],factors['stability']) or np.isclose(
        r['weight'],train.prefix.stability_weight(r['step'],factors['stability']),rtol=0.,atol=1e-12)
        for r in stability), 'Changed stability schedule')
    capture = snapshot_series(root,g)
    return dict(work=used,stability=stability,early_probes=probes,late_probes=late,
                curvature_forward=curvature,coarse_geometry=capture)


def checked_arm(f,args,batch,arm,control):
    # Replace only archived trajectory replay. The Gate 34 completion, receipt, SDF and checkpoint gates carry forward.
    check_arm = compiled(screen.full.checked_arm, (
        ('==300000','==STOP'),('==300 and','==STOP//1000 and'),("['300000']","[str(STOP)]"),
        ("g['prefix_work']==f['prefix_work']", "prefix_work_valid(g['prefix_work'],f['prefix_work'])"),
        ("""    archive=prefix_inputs(f,arm)
    short=dict(g,training_witnesses=[r for r in g['training_witnesses'] if r['completed']<=1000])
    require(compare_prefix(short,read(archive/'receipt.json'),train,archive)==g['prefix_gate']['max_abs'],
            'Offline prefix replay differs')""",
         "    require(g['prefix_gate']==prefix_gate(g,f['control']),'Offline Gate 35 lifecycle replay differs')"),
    ), STOP=train.screen.STOP,G_KEEP=train.screen.KEEP,prefix_gate=train.prefix_gate,prefix_work_valid=train.prefix_work_valid)
    root,g,x,mesh = check_arm(f,args,batch,arm)
    screen.read_sidecars(root,g)
    require(x['material_handoff']['checkpoint']==g['endpoint_checkpoint'],'Detached Gate 35 endpoint')
    return root,g,x,mesh,diagnostic_evidence(f,root,g,arm,control)


def ray_agreement(control, treatment, pool):
    counts = {}
    with np.load(control/'ray-shuffle-rng.npz',allow_pickle=False) as a, \
            np.load(treatment/'ray-shuffle-rng.npz',allow_pickle=False) as b:
        for i in (0,1):
            counts[str(i+1)] = {k:bool(np.array_equal(a[k][i],b[k][i])) for k in ('before','after')}
    ref,candidate = [np.load(root/'ray-order.npy',mmap_mode='r',allow_pickle=False) for root in (control,treatment)]
    matching = 0
    for i in range(0,pool,1_000_000):
        matching += int(np.count_nonzero(ref[i:i+1_000_000]==candidate[i:i+1_000_000]))
    return dict(shuffle_rng_equal=counts,final_slots_equal=matching,final_slots=pool,
                matching_initial_training_prefix=True)


def held_scores(f,scenes,context,out):
    evaluate = compiled(full.held_scores, (
        ("        common=scan_hit & hit['original'] & hit['continuous'] & hit['gate31']\n"
         "        paired=scan_hit & hit['original'] & hit['continuous']",
         "        common=np.logical_and.reduce([scan_hit,*hit.values()])\n"
         "        pairs={k:scan_hit&hit[a]&hit[b] for k,(a,b) in PAIRS.items()}"),
        ("            if method in ARMS:\n                scopes['A_B_common']=paired",
         "            scopes.update({k:v for k,v in pairs.items() if method in PAIRS[k]})"),
        ("three_way=common.reshape(h,w)","all_methods=common.reshape(h,w)"),
    ), ARMS=SCORED, METHODS=METHODS, PAIRS=PAIRS)
    return evaluate(f,scenes,context,out)


def tray_scores(f,scenes,out):
    evaluate = compiled(full.tray_scores, (
        ("    paired=np.isfinite(scans['original'][0]) & np.isfinite(scans['continuous'][0])",
         "    pairs={k:np.isfinite(scans[a][0]) & np.isfinite(scans[b][0]) for k,(a,b) in PAIRS.items()}"),
        ("        for label,support in (('own',np.isfinite(height)),('all_methods',common),('A_B_common',paired)):\n"
         "            if label=='A_B_common' and method=='gate31':\n                continue",
         "        scopes=dict(own=np.isfinite(height),all_methods=common)\n"
         "        scopes.update({k:v for k,v in pairs.items() if method in PAIRS[k]})\n"
         "        for label,support in scopes.items():"),
    ), METHODS=METHODS, PAIRS=PAIRS)
    return evaluate(f,scenes,out)


def primary_tray(tray):
    contrasts = {}
    for scope,arms in PAIRS.items():
        metrics = {}
        for arm in arms:
            row = tray[arm][scope]
            recess = row['recess']
            metrics[arm] = dict(recess=recess,absolute_recess_bias=abs(recess['scan_minus_candidate']) if recess else None,
                                wall=row['wall'],floor_relief=row['floor_detail'])
        contrasts[scope] = metrics
    return contrasts


def figures(out,f,validation,diagnostics):
    draw = compiled(full.figures, (
        ("continuous='#d55e00',gate31='#009e73'", "strong='#d55e00',zero='#009e73',gate31='#777777'"),
        ("ncol=4","ncol=5"),
    ))
    draw(out,f['regional'],validation)
    import matplotlib.pyplot as plt

    fig,axes = plt.subplots(2,2,figsize=(8,5.6),layout='constrained')
    for arm,d in diagnostics.items():
        rows=d['stability']
        for ax,term in zip(axes[0],('inner','outer')):
            ax.plot([r['step'] for r in rows],[r[term]['weighted_loss'] for r in rows],lw=.75,label=arm)
            ax.set_yscale('symlog',linthresh=1e-5)
            ax.set_ylabel(f'Weighted {term} stability')
            ax.set_xlabel('Zero-based update')
        if 'curvature_forward' in d:
            rows=d['curvature_forward']
            axes[1,0].plot([r['step'] for r in rows],[r['locally_gradient_eligible']/max(1,r['samples']) for r in rows],
                           '.-',label=arm)
        points=d['coarse_geometry']
        axes[1,1].plot([int(k) for k in points],[x['negative_grid_nodes']/x['grid_nodes'] for x in points.values()],
                       '.-',label=arm)
    axes[1,0].set_xscale('symlog',linthresh=1000)
    axes[1,0].set(xlabel='Zero-based update',ylabel='Clamp-gradient eligible fraction')
    axes[1,1].set(xlabel='Completed updates',ylabel='Negative grid fraction')
    for ax in axes.flat:
        ax.legend(frameon=False)
    fig.savefig(out/'regularization-trajectories.pdf')
    plt.close(fig)


def verify(f,args,batch):
    require((batch/'image-id.txt').read_text().strip()==f['image'],'Detached Gate 35 runtime')
    archived,control,prior = gate.archived_control(f,deep=True)
    context = full.context_inputs(f)
    archive = f['context']
    out = batch/'comparison'
    out.mkdir()
    proof = {}
    scenes = {}
    samples = {}
    distances = {}
    work = 0
    diagnostics = {}
    validation = {}
    topology = {}
    archived_root = archived/'original-train'
    diagnostics['original'] = dict(stability=train.screen.full.load_ledger(archived_root/train.legacy.LEDGER),
                                  early_probes=control['probes'],coarse_geometry=snapshot_series(archived_root,control))
    scan,vertices,faces = full.metric_scene(check(Path(f['reference_path']),f['reference']))
    n = f['offline']['surface_samples_per_mesh']
    scan_points = full.area_samples(vertices,faces,n)
    for arm in SCORED:
        if arm=='original':
            root,g,x,mesh = (archived_root,control,read(archived/'original-extract/receipt.json'),
                             archived/'original-extract/candidate.ply')
            with np.load(archived/'comparison/surface-distances.npz',allow_pickle=False) as z:
                a,b = z['original_to_scan'],z['scan_to_original']
        else:
            root,g,x,mesh,diagnostics[arm] = checked_arm(f,args,batch,arm,control)
            proof[arm] = dict(native_training=item(root/'receipt.json'),
                              native_extraction=item(batch/f'{arm}-extract'/'receipt.json'),mesh=item(mesh),
                              sampling_vs_A=ray_agreement(archived_root,root,train.screen.POOL),
                              work=g['work'],extraction_work=x['work'],continuation=g['continuation'],
                              fitting_support=x['material_handoff'],fitting_support_by_camera=x['inventory'],
                              mask_trajectory=item(root/'mask-components.jsonl'),
                              training_seconds=g['wall_seconds'],extraction_seconds=x['wall_seconds'])
        scene,v,t = full.metric_scene(mesh)
        scenes[arm] = scene
        if arm!='original':
            a,b = full.distance(scan,full.area_samples(v,t,n)),full.distance(scene,scan_points)
            work += len(a)+len(b)
        require(len(a)==len(b)==n,'Detached bidirectional mesh sample count')
        samples[f'{arm}_to_scan'],samples[f'scan_to_{arm}'] = a,b
        distances[arm] = full.surface_scores(a,b)
        topology[arm] = x['geometry']['topology_after']
        validation[arm] = prior['validation']['original'] if arm=='original' else screen.validation_rows(root/'logs/val.txt')
        require(abs(validation[arm][-1]['psnr']-g['last_validation']['native_PSNR'])<=5e-6,'Detached final validation')
    np.savez_compressed(out/'surface-distances.npz',**samples)
    gate31 = full.read(full.ROOT/archive['extraction']['path'])
    scene31,_,_ = full.metric_scene(check(Path(archive['mesh_path']),gate31['geometry']['mesh']))
    with (full.ROOT/archive['validation']['path']).open() as stream:
        validation['gate31'] = [{k:int(v) if k=='step' else float(v) for k,v in row.items()} for row in full.csv.DictReader(stream)]
    held,held_work = held_scores(f,scenes,context,out)
    tray,tray_work = tray_scores(f,dict(scenes,gate31=scene31,scan=scan),out)
    require(work==f['offline']['distance_queries'],'Detached Gate 35 distance work')
    write(out/'analysis.json',dict(primary_endpoint=150000, arms=proof, control=f['control'],held=held,tray=tray,
          primary_tray=primary_tray(tray),topology=topology,bidirectional_surface=distances,
          context=dict(B_150k=dict(held=prior['held']['pooled']['continuous'],tray=prior['tray']['continuous']['own'],
                                    surface=prior['bidirectional_surface']['continuous'],topology=prior['topology']['continuous']),
                       Gate31_300k=dict(surface=prior['bidirectional_surface']['gate31'],topology=prior['topology']['gate31'])),
          diagnostics=diagnostics,validation=validation,work=dict(held_primary_rays=held_work,tray_profile_rays=tray_work,
                                                                 distance_queries=work)))
    figures(out,f,validation,diagnostics)
    write(batch/'verification.json',dict(full.identity(f,args,'verify'), status='complete', control=f['control'],
          results={p.name:item(p) for p in sorted(out.iterdir())}))
