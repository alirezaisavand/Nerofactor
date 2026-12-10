"""Combine sealed Bear geometry with freshly verified material and held evidence."""
import json
from math import ceil
from pathlib import Path

import numpy as np

from benchmarks.bell_nero_gate29 import check, item, read, write
from benchmarks.bell_geometry_rgb_gate12 import BASE, HIGH
from benchmarks.neural_observation_e16 import compatibility
from experiments.analyze_bear_gate31 import appearance, figure, phase, summary
from experiments.bear_gate31 import HELD_MASK_ROLE, identity
from experiments.bear_gate31_adapters import APPEARANCE_SIZE
from experiments.bear_gate31_native import ARM, admission, compatibility_work, numeric
from experiments.bell_illumination_reference_gate15 import convergence
from experiments.bell_joint_held_gate20 import endpoint_light
from experiments.prepare_bear_gate31 import staged_members
from infrastructure.signatures import require


def verify_compatibility(f,args,batch,record):
    root=batch/'compatibility'
    public=admission(f,args,root/'public')
    ref=read(check(root/'private/receipt.json',public['reference_receipt']))
    state=numeric(check(root/'private/compatibility.npz',ref['outputs']['compatibility.npz']))
    draws=numeric(root/'native-components.npz')
    ids=f['parent']['compatibility_pixel_ids']
    np.testing.assert_array_equal(state['pixels'],ids)
    np.testing.assert_array_equal(draws['pixel_indices'],ids)
    require(draws['components'].shape==(32,24,3,3)
            and draws['direction_hashes'].shape==(32,2,32),'Incomplete native compatibility captures')
    refined=set(ref['refined'])
    require(len(refined)==len(ref['refined']) and refined<=set(ids),'Detached compatibility refinement')
    directions=len(ids)*sum(n*n for n in BASE)+len(refined)*sum(n*n for n in HIGH)
    fine,coarse=state['components'][1,:,0,2],state['components'][0,:,0,2]
    gate=compatibility(draws['components'][:,:,2],fine,abs(fine-coarse),.001,.02)
    require(gate['passed'] and gate['precision_adequate'] and public['gate']==record['gate']
            and gate['component_failures']==record['gate']['component_failures']
            and all(row['passed'] for row in convergence(state,('truth',))['truth'].values())
            and all(row['passed'] for row in ref['convergence']['truth'].values())
            and all(record['work'][k]==n for k,n in compatibility_work(f).items())
            and record['work']['independent_BRDF_point_directions']
            ==record['work']['independent_shadow_directions']==directions,
            'Archived compatibility or independent convergence differs')
    return public,gate


def training(f,args,batch,handoff,phase_receipt,public):
    history=batch/'material'/ARM
    r=read(check(history/'recovery.json',phase_receipt['material_receipt']))
    require(all(r[k]==v for k,v in identity(f,args,ARM).items())
            and r['arm']==ARM and r['status']=='complete' and r['scientific_work_complete'] and r['cleanup_verified']
            and r['optimizer_returns']==10000 and r['diffuse_white_in_objective']
            and r['historical_arm_initial_parity_verified'] and r['initial']==read(history/'initial.json')
            and item(history/'initial.json')==r['outputs']['initial.json']
            and r['geometry_admission_sha256']==f['parent']['handoff']['sha256']
            and r['benchmark_sha256']==f['acquisition_manifest']['sha256']
            and not r['oracle_assisted_correspondence'] and r['research_G_handoff_admitted']
            and r['physical_tensor_admission']['passed'] and r['paired_initial_gate']['passed']
            and r['native_reference_gate']==public['gate'] and r['compatibility_diffuse']==public['diffuse_witness']
            and r['effective_lighting']=='original A directional outer_light MLP'
            and r['indirect_illumination']=='identically zero'
            and r['policy']['diffuse_white_prior']==.01 and r['policy']['seed']==6033
            and r['trainable_parameters']['outer_light']==151814 and r['trainable_parameters']['inner_light']==0
            and r['counters']==phase_receipt['work']==f['exact_material_work']
            and phase_receipt['checkpoint_loads']==5
            and phase_receipt['compatibility_admission']==item(batch/'compatibility/public/admission.json')
            and [z['step'] for z in r['saved_endpoints']]==[0,*f['steps']],
            'Bear material identity, admission, work or ledger differs')
    for name,file_identity in r['outputs'].items():
        check(history/name,file_identity)
    anchor=check(Path(f['initial_root'])/'ambient.json',f['initial']['ambient'])
    require(r['initial']==read(anchor) and
            {p.name for p in history.glob('checkpoint-*.pth')}=={f'checkpoint-{s:05d}.pth' for s in f['steps']},
            'Fresh initialization or checkpoint inventory differs')
    check(history/'photometric-indices.u32le',dict(bytes=5120000*4,sha256=handoff['index_sha256']))
    for name in ('sampling-tapes.jsonl','gaussian-tapes.jsonl'):
        with (history/name).open() as stream:
            require([json.loads(row)['step'] for row in stream]==list(range(10000)),'Incomplete '+name)
    with (history/'training.jsonl').open() as stream:
        rows=[json.loads(line) for line in stream]
    require([row['completed_updates'] for row in rows]==list(range(1,10001))
            and [row['completed_updates'] for row in rows if 'gradient_interactions' in row]==[1,*f['steps']],
            'Incomplete optimizer or gradient chronology')
    require([row['step'] for row in r['learned_light_witnesses']]==[0,*f['steps']]
            and all(row['outer_adam_updates']==row['step'] and row['inner_adam_states']==0
                    for row in r['learned_light_witnesses']), 'Light optimizer chronology differs')
    endpoint_light(history,r)
    return r,rows


def verify_held(f,batch,record,recovery):
    cases={f'{i}-{route}' for _,i in f['split']['held_view_nvs']
           for route in ('learned',*f['relighting_views'].get(str(i),[]))}
    require(set(record['cases'])==cases and len(cases)==f['held_routes'] and record['checkpoint_loads']==1
            and record['restored_material']['checkpoint']==recovery['outputs']['checkpoint-10000.pth']
            and record['restored_material']['variant']==recovery['initial']['variant']
            and record['restored_material']['outer_sha256']==recovery['learned_light_witnesses'][-1]['outer_sha256'],
            'Detached held restoration or route inventory')
    calls=shadows=0
    fields={}
    for name in sorted(cases):
        row=record['cases'][name]
        path=batch/'held'/name
        capture=path/'rgb-and-support.npz'
        check(capture,dict(bytes=capture.stat().st_size,sha256=row['capture_sha256']))
        z=numeric(capture)
        mask=z['shaded']
        require(mask.shape==APPEARANCE_SIZE and mask.dtype==z['trace_hit'].dtype==np.bool_
                and not (mask&~z['trace_hit']).any() and row['rng_restored']
                and int(mask.sum())==row['shaded'] and int(z['trace_hit'].sum())==row['trace_hits'],
                'Detached held support or RNG')
        np.testing.assert_allclose(z['linear_rgb'],z['linear_diffuse']+z['linear_specular'],rtol=2e-6,atol=2e-7)
        draws=8*ceil(row['shaded']/512)
        require(row['lighting_dispatch_calls']>0 and row['path']==name,'Missing held light dispatch')
        calls+=draws
        shadows+=8*row['shaded']*1536
        if name.endswith('-learned'):
            maps=numeric(path/'materials.npz')
            require(np.array_equal(maps['hit_mask'],mask),'Detached material map support')
            fields[name.split('-')[0]]=dict(
                base_color_RGB={str(i):summary(maps['kd'][mask,i]) for i in range(3)},
                metallicity=summary(maps['metallic'][mask,0]),
                major_width=summary(maps['major_width'][mask,0]),
                minor_width=summary(maps['minor_width'][mask,0]),
                normalized_anisotropy_gap=summary(maps['anisotropy_gap'][mask,0]),
                orientation_display_eligible=int((maps['anisotropy_gap'][mask,0]>=.1).sum()),
                diffuse=summary(z['linear_diffuse'][mask].ravel()),specular=summary(z['linear_specular'][mask].ravel()))
    primaries=len(f['split']['held_view_nvs'])*int(np.prod(APPEARANCE_SIZE))
    require(record['work']==dict(primary_rays=primaries,shader_calls=calls,shadow_rays=shadows),
            'Captured held work counters differ')
    return fields


def trajectory(out,rows,endpoints):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,3,figsize=(10.5,3.1),layout='constrained')
    for key,label in (('RGB_loss','RGB'),('material_prior','Material prior'),('diffuse_white_prior','Diffuse white')):
        terms=np.array([r[key] for r in rows]).reshape(100,100).mean(1)
        ax[0].plot(np.arange(100,10001,100),terms,label=label)
    ax[0].set_ylabel('Training objective component')
    ax[0].legend(frameon=False,fontsize=8)
    steps=[x['step'] for x in endpoints]
    for key,label in (('RGB_linear_RMSE','Shaded support'),('full_raster_RGB_RMSE','Full raster')):
        ax[1].plot(steps,[x['metrics']['49'][key] for x in endpoints],'-o',label=label)
    ax[1].set_ylabel('Camera 49 RGB RMSE')
    ax[1].legend(frameon=False,fontsize=8)
    means=np.asarray([x['metrics']['illumination']['mean_spherical'] for x in endpoints])
    for i,color in enumerate(('r','g','b')):
        ax[2].plot(steps,means[:,i],'-o',color=color)
    ax[2].set_ylabel('Estimated spherical mean light')
    for a in ax:
        a.set_xlabel('Completed updates')
    fig.savefig(out/'material-light-trajectories.pdf')
    plt.close(fig)


def verify(f,args,batch,handoff,parent_verification,parent_results):
    from importlib.metadata import version
    require({k:version(k) for k in f['cpu_runtime']}==f['cpu_runtime']
            and (batch/'image-id.txt').read_text().strip()==f['image'],'Detached Bear runtime')
    c,a,h=(phase(f,args,batch,k) for k in ('compatibility','material','held'))
    for stage,receipt in (('compatibility',c),('material',a),('held',h)):
        limits=f['work']['A_train' if stage=='material' else stage]
        require(receipt['parent_geometry']==f['parent']['identity'] and receipt['backend']==f['backend']
                and set(receipt['work'])==set(limits)
                and all(0<=n<=limits[k] for k,n in receipt['work'].items()),'Detached Bear phase data or work')
    public,replay=verify_compatibility(f,args,batch,c)
    recovery,rows=training(f,args,batch,handoff,a,public)
    fields=verify_held(f,batch,h,recovery)
    archived=Path(f['parent']['geometry_audit'])
    root=archived/'held-input'
    held=read(batch/'held-manifest.json')
    require(all(held[k]==v for k,v in identity(f,args,'held-input').items())
            and held['mask_role']==HELD_MASK_ROLE and all(
                parent_verification['artifacts']['held-input/'+path]==v for path,v in held['files'].items()),
            'Detached held photograph staging')
    staged_members(root,held['files'],('held_view_nvs',),f['split'])
    for i in (5,35,65):
        path=f'geometry-camera-{i}.npz'
        check(archived/path,parent_verification['artifacts'][path])
    out=batch/'analysis'
    out.mkdir()
    result=dict(identity(f,args,'verify'),parent_geometry=f['parent']['identity'],
            parent_geometry_verification=f['parent']['geometry_verification'],
            material_status='complete',geometry_reused=True,
            original_geometry=parent_results,appearance=appearance(f,batch,root,out),estimated_fields=fields,
            compatibility_replay=replay,optimizer_exposures=5120000,fitting_pool=handoff['pool'],
            effective_fit_passes=5120000/handoff['pool'],budget_claim='fixed 10k transfer; convergence unestablished',
            material_validation_trajectory=recovery['saved_endpoints'],
            learned_light_trajectory=recovery['learned_light_witnesses'],
            runtime={k:{name:r[name] for name in ('wall_seconds','peak_cuda_allocated_bytes','peak_RSS_bytes','work')}
                     for k,r in (('compatibility',c),('material',a),('held',h))})
    figure(f,out,batch,root,True,geometry_input=archived)
    trajectory(out,rows,recovery['saved_endpoints'])
    write(out/'results.json',result)
    write(batch/'verification.json',dict(identity(f,args,'verify'),status='complete',
          parent_geometry=f['parent']['identity'],parent_geometry_verification=f['parent']['geometry_verification'],
          material_executed=True,results=item(out/'results.json'),
          artifacts={p.relative_to(batch).as_posix():item(p) for p in sorted(batch.rglob('*'))
                     if p.is_file() and not p.is_symlink() and p.name not in
                     ('host-console.txt','verify-console.txt','host-exit-code.txt','verify-exit-code.txt')}))
