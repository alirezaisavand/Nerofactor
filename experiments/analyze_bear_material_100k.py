"""File-only replay admission and matched Bear 10k/100k analysis."""
from hashlib import sha256
import inspect
import json
from pathlib import Path

import numpy as np

from benchmarks.bell_nero_gate29 import check, item, read, write
from experiments import analyze_bear_gate31 as scores
from experiments import analyze_bear_gate31_material_continuation as previous
from experiments import prepare_bear_material_100k as resume
from experiments.bear_gate31 import identity
from experiments.bear_gate31_native import ARM, numeric, image
from experiments.bear_gate31_adapters import APPEARANCE_SIZE
from experiments.bear_material_100k import archive_inputs, check_replay_admission
from experiments.bell_tensor_gate16_v2 import replace
from infrastructure.signatures import require


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def verify_fit(f,args,batch,worker,phase_receipt,*,verify_ledgers=True):
    work=f['phase_work'][worker]
    spec=f['extension'][worker]
    start,end=spec['iterations']
    endpoints=spec.get('endpoints',[])
    history=batch/worker/ARM
    r=read(check(history/'recovery.json',phase_receipt['material_receipt']))
    wanted={k:v for k,v in work.items() if k not in ('optimizer_updates','fitting_observations')}
    expected_restore=dict(step=start, checkpoint=spec['archived_identity'], cursor=start*resume.BATCH,
        cuda_rng_sha256=(f['boundary']['replay_witnesses']['checkpoint_cuda_sha256']
                         if worker=='replay' else f['boundary']['final_cuda_sha256']),
        inner_sha256=f['parent_inner_sha256'], outer_sha256=f['boundary']['outer_light_hashes'][str(start)])
    require(all(r[k]==v for k,v in identity(f,args,ARM).items())
            and r['arm']==ARM and r['status']=='complete' and r['scientific_work_complete'] and r['cleanup_verified']
            and r['optimizer_returns']==work['optimizer_updates'] and r['counters']==wanted
            and phase_receipt['work']==phase_receipt['exact_material_work']==work
            and phase_receipt['non_cuda_RNG_unchanged'] and phase_receipt['archived_checkpoint_loads']==1
            and phase_receipt['checkpoint_loads']==len(endpoints)
            and phase_receipt['compatibility_admission']==f['archived_compatibility']['admission.json']
            and phase_receipt['illumination_directions']==spec.get('illum_grid_directions_max',0)
            and phase_receipt['backend']==r['backend']==f['backend']
            and r['restoration']==expected_restore and r['historical_arm_initial_parity_verified']
            and r['initial']==read(check(history/'initial.json',f['boundary']['artifacts']['initial.json']))
            and r['benchmark_sha256']==f['acquisition_manifest']['sha256']
            and r['geometry_admission_sha256']==f['parent']['handoff']['sha256']
            and not r['oracle_assisted_correspondence'] and r['research_G_handoff_admitted']
            and r['effective_lighting']=='original A directional outer_light MLP'
            and r['indirect_illumination']=='identically zero'
            and r['diffuse_white_in_objective'] and r['policy']['diffuse_white_prior']==.01
            and r['trainable_parameters']['outer_light']==151814 and r['trainable_parameters']['inner_light']==0
            and [row['step'] for row in r['saved_endpoints']]==endpoints
            and r.get('validation_rng_restored',[])==endpoints, 'Detached Bear '+worker+' scientific evidence')
    names=[f'checkpoint-{n:05d}.pth' for n in endpoints]
    require({p.name for p in history.glob('checkpoint-*.pth')}==set(names)
            and phase_receipt['checkpoint_reads']==[dict(role='archive',file=spec['archived_identity']),
                       *(dict(role='roundtrip',file=r['outputs'][n]) for n in names)],
            'Unexpected checkpoint write or read window inventory')
    if not verify_ledgers:
        check(history/names[-1],r['outputs'][names[-1]])
        return r
    for name,value in r['outputs'].items():
        check(history/name,value)
    expected_indices=dict(bytes=work['fitting_observations']*4,sha256=spec['photometric_index_sha256'])
    check(history/'photometric-indices.u32le',expected_indices)
    require(r['outputs']['photometric-indices.u32le']==expected_indices,'Index ledger receipt mismatch')
    log=rows(history/'training.jsonl')
    require([row['completed_updates'] for row in log]==list(range(start+1,end+1))
            and [row['completed_updates'] for row in log if 'gradient_interactions' in row]==
                list(range((start//2000+1)*2000,end+1,2000)), 'Detached Bear optimization chronology')
    steps=np.arange(start,end)
    lr=.0005*((np.cos(np.pi*(steps-1000)/(100000-1000))+1)*.5*.8+.2)
    np.testing.assert_allclose([row['lr'] for row in log],lr,atol=1e-17,rtol=0)
    if worker=='replay':
        resume.replay_gate(f['boundary']['replay_witnesses'],rows(history/'sampling-tapes.jsonl'),
                           rows(history/'gaussian-tapes.jsonl'),log)
    else:
        verify_tapes(f,history,start,end,expected_restore['cuda_rng_sha256'],endpoints)
        light=r['learned_light_witnesses']
        require([l['step'] for l in light]==endpoints and all(
            l['outer_adam_updates']==l['step'] and l['inner_adam_states']==0
            and l['inner_sha256']==expected_restore['inner_sha256'] for l in light), 'Light Adam chronology changed')
        endpoint_light=replace(inspect.getsource(previous.endpoint_light),(
            ("step-10000/outer-light-state.npz","step-100000/outer-light-state.npz"),
        ))
        ns=dict(previous.endpoint_light.__globals__)
        exec(compile(endpoint_light,'bear-100k-light-verification','exec'),ns)
        ns['endpoint_light'](history,r)
    return r,log


def verify_tapes(f,history,start,end,first_rng,endpoints):
    witnesses={s-1 for s in endpoints}
    request_inventory=[('rand',[512,1024]),('rand',[512,1024]),('rand',[512,1,1]),
                       ('rand',[512,1]),('normal',[512,1])]
    offset=f['recipe']['representation']['training_tape_seed_offset']
    prior=first_rng
    with (history/'sampling-tapes.jsonl').open() as uniforms, (history/'gaussian-tapes.jsonl').open() as gaussian:
        for step in range(start,end):
            row=json.loads(uniforms.readline())
            gauss=json.loads(gaussian.readline())
            req=row['requests']
            hashes=step in witnesses
            require(row['step']==gauss['step']==step and row['RNG_before']==req[0]['RNG_before']==prior
                    and row['RNG_after']==req[-1]['RNG_after']
                    and [(q['function'],q['shape']) for q in req]==request_inventory
                    and all(q['dtype']=='torch.float32' and q['device']=='cuda:0'
                            and ('values_sha256' in q)==hashes for q in req)
                    and all(a['RNG_after']==b['RNG_before'] for a,b in zip(req,req[1:]))
                    and gauss['seed']==offset+step and gauss['shape']==[512,1024,3]
                    and ('values_sha256' in gauss)==hashes,'Detached Bear absolute-step tape')
            prior=row['RNG_after']
        require(not uniforms.readline() and not gaussian.readline(),'Additional tape rows')


def replay_witness(f,args,batch):
    p=scores.phase(f,args,batch,'replay')
    r,_=verify_fit(f,args,batch,'replay',p)
    spec=f['extension']['replay']
    return dict(identity(f,args,'admit-replay'), passed=True, archived_step=resume.REPLAY[0],
                archived_checkpoint=spec['archived_identity'],owned_checkpoint_reads=p['checkpoint_loads'],
                archive_checkpoint_reads=p['archived_checkpoint_loads'],indices=spec['photometric_index_sha256'],
                steps=list(range(*resume.REPLAY)),receipt=item(batch/'replay/receipt.json'),
                scalar_rtol=spec['scalar_rtol'],scalar_atol=spec['scalar_atol'],
                witnesses={name:r['outputs'][name] for name in
                           ('sampling-tapes.jsonl','gaussian-tapes.jsonl','training.jsonl')})


def admit_replay(f,args,batch):
    write(batch/'replay-admission.json',replay_witness(f,args,batch))


def held_metrics(f, batch, receipt, recovery):
    source=replace(inspect.getsource(previous.verify_held),(
        ("checkpoint-10000.pth","checkpoint-100000.pth"),
    ))
    ns=dict(vars(previous))
    exec(compile(source,'bear-100k-held-verification','exec'),ns)
    return ns['verify_held'](f,batch,receipt,recovery)


def held_comparison(f,batch,old_manifest,cases):
    pooled={}
    for name in sorted(cases):
        leaf=f'held/{name}/rgb-and-support.npz'
        a=numeric(check(resume.ORIGINAL_BATCH/leaf,old_manifest['artifacts'][leaf]))
        b=numeric(batch/leaf)
        for mask in ('shaded','trace_hit'):
            np.testing.assert_array_equal(a[mask],b[mask])
        route=name.split('-',1)[1]
        for key in ('linear_rgb','linear_diffuse','linear_specular'):
            delta=a[key][a['shaded']].astype(float)-b[key][b['shaded']]
            row=pooled.setdefault(route,{}).setdefault(key,dict(SSE=0.,channels=0))
            row['SSE']+=float((delta**2).sum())
            row['channels']+=delta.size
    for route in pooled.values():
        for row in route.values():
            row['RMSE_change_between_predictions']=float(np.sqrt(row['SSE']/row['channels']))
    return pooled


def figures(f,out,batch,held,training,endpoints):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(1,3,figsize=(10,3),layout='constrained')
    for key,label in (('RGB_loss','RGB'),('material_prior','Material prior'),('diffuse_white_prior','Diffuse white')):
        avg=np.asarray([r[key] for r in training]).reshape(200,500).mean(1)
        axes[0].plot(np.arange(500,100001,500),avg,label=label)
    axes[0].legend(fontsize=8)
    axes[0].set_ylabel('Training objective')
    axes[0].set_yscale('log')
    steps=[x['step'] for x in endpoints]
    for ax in axes:
        ax.axvline(10000,color='.6',linestyle=':')
        ax.set_xlabel('Completed updates')
    axes[1].plot(steps,[x['metrics']['49']['RGB_linear_RMSE'] for x in endpoints],'o-')
    axes[1].set_ylabel('Validation linear RGB RMSE')
    for channel,color in enumerate(('r','g','b')):
        axes[2].plot(steps,[x['metrics']['illumination']['mean_spherical'][channel] for x in endpoints],'o-',color=color)
    axes[2].set_ylabel('Spherical mean light')
    fig.savefig(out/'material-light-trajectories.pdf')
    plt.close(fig)

    fig,axes=plt.subplots(3,7,figsize=(15,6),layout='constrained')
    photos={c:n for n,c in f['split']['held_view_nvs']}
    for row,c in enumerate((5,35,65)):
        photo=image(held/'held_view_nvs/rgb'/photos[c],APPEARANCE_SIZE)
        values=[photo]
        for name,leaf in (('learned','rgb-and-support.npz'),('third','rgb-and-support.npz'),('learned','materials.npz')):
            for root in (resume.ORIGINAL_BATCH,batch):
                captured=numeric(root/f'held/{c}-{name}'/leaf)
                values.append(np.clip(captured['srgb'],0,1) if leaf.startswith('rgb') else
                              captured['anisotropy_gap'].squeeze(-1))
        for j,(ax,value) in enumerate(zip(axes[row],values)):
            ax.imshow(value,**(dict(cmap='viridis',vmin=0,vmax=1) if j>=5 else {}))
            ax.set_xticks([]);ax.set_yticks([])
            if row==0:
                ax.set_title(('Photo','10k fitted','100k fitted','10k third','100k third','10k width gap','100k width gap')[j])
        axes[row,0].set_ylabel(str(c))
    fig.savefig(out/'bear-held-10k-100k.pdf',dpi=180)
    plt.close(fig)


def verify(f,args,batch):
    from importlib.metadata import version
    from experiments.prepare_bear_gate31 import staged_members

    require({k:version(k) for k in f['cpu_runtime']}==f['cpu_runtime']
            and (batch/'image-id.txt').read_text().strip()==f['image'],'Detached Bear file-only runtime')
    replay=check_replay_admission(f,args,batch/'replay-admission.json')
    require(replay==replay_witness(f,args,batch),'Offline replay admission differs')
    training=scores.phase(f,args,batch,'continuation')
    recovery,suffix=verify_fit(f,args,batch,'continuation',training)
    held=scores.phase(f,args,batch,'held')
    require(held['backend']==f['backend'] and held['work']==f['phase_work']['held']
            and {k:{name:r[name] for name in ('shaded','trace_hits')} for k,r in held['cases'].items()}
                ==f['extension']['held']['recipes'], 'Detached frozen held inventory')
    fields=held_metrics(f,batch,held,recovery)
    old,old_recovery=archive_inputs(f)
    parent=resume.ORIGINAL_BATCH/'material'/ARM
    history=batch/'continuation'/ARM
    combined=sha256()
    for root,key in ((parent,f['boundary']['artifacts']['photometric-indices.u32le']),
                     (history,recovery['outputs']['photometric-indices.u32le'])):
        with check(root/'photometric-indices.u32le',key).open('rb') as stream:
            for chunk in iter(lambda:stream.read(2**20),b''):
                combined.update(chunk)
    require(combined.hexdigest()==f['boundary']['combined_observation_sha256'],'Combined exposure stream differs')
    old_rows=rows(check(parent/'training.jsonl',f['boundary']['artifacts']['training.jsonl']))
    old_result=read(check(resume.ORIGINAL_BATCH/'analysis/results.json',old['results']))
    inputs=Path(f['parent']['geometry_audit'])/'held-input'
    held_manifest=read(batch/'held-manifest.json')
    original_manifest=read(check(resume.ORIGINAL_BATCH/'held-manifest.json',f['archived_host']['held-manifest.json']))
    require(all(held_manifest[k]==v for k,v in identity(f,args,'held-input').items())
            and held_manifest['files']==original_manifest['files']
            and held_manifest['mask_role']==original_manifest['mask_role'],'Held scoring definitions differ')
    staged_members(inputs,held_manifest['files'],('held_view_nvs',),f['split'])
    out=batch/'analysis'
    out.mkdir()
    comparison=held_comparison(f,batch,old,held['cases'])
    endpoints=old_recovery['saved_endpoints']+recovery['saved_endpoints']
    result=dict(identity(f,args,'verify'), archived_identity=f['archived_identity'], receiving_geometry=f['parent']['mesh'],
                replay=replay, fitting_pool=resume.POOL, checkpoint_reads=8, optimizer_replay_updates=2,
                combined_index_sha256=combined.hexdigest(), fitting_exposures=dict(archived=5120000,suffix=46080000,total=51200000),
                effective_passes=51200000/resume.POOL, validation_trajectory=endpoints,
                light_trajectory=old_recovery['learned_light_witnesses']+recovery['learned_light_witnesses'],
                appearance_10k=old_result['appearance'], appearance_100k=scores.appearance(f,batch,inputs,out),
                estimated_fields_10k=old_result['estimated_fields'],estimated_fields_100k=fields,
                same_pixel_prediction_differences=comparison, support='identical trace and shaded masks on all routes',
                runtime={p:{k:r[k] for k in ('wall_seconds','work','peak_RSS_bytes','peak_cuda_allocated_bytes')}
                         for p,r in (('replay',read(batch/'replay/receipt.json')),('continuation',training),('held',held))},
                interpretation='Photo and proxy-light comparisons on the same geometry. Material truth and calibrated relighting are unavailable.')
    figures(f,out,batch,inputs,old_rows+suffix,endpoints)
    write(out/'results.json',result)
    write(batch/'verification.json',dict(identity(f,args,'verify'),status='complete',results=item(out/'results.json'),
          artifacts={p.relative_to(batch).as_posix():item(p) for p in sorted(batch.rglob('*'))
                     if p.is_file() and not p.is_symlink() and p.name not in
                     ('host-console.txt','verify-console.txt','host-exit-code.txt','verify-exit-code.txt')}))
