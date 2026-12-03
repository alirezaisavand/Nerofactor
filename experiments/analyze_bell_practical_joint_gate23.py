"""File-only physical truth, phase replay, and complete-pipeline comparisons."""
from pathlib import Path
import csv
import json
import numpy as np
from benchmarks import bell_practical_joint_gate23 as m
from experiments import bell_illumination_reference_gate15 as reference
from experiments.analyze_bell_material_geometry_gate13 import physical,distribution
from experiments.cat_confirmation_render_gate18 import solve
from experiments.bell_joint_held_gate20 import numeric_state_hash
from experiments.donut_reconstructed_geometry_v1 import save


def training_receipt(f,args,root,check_files=False):
    r=m.read(root/'recovery.json')
    m.require(all(r.get(k)==v for k,v in m.identity(f,args,m.ARM).items() if k!='phase') and
              r['arm']==m.ARM and r['status']=='complete' and r['scientific_work_complete'] and
              r['cleanup_verified'] and r['optimizer_returns']==10000 and r['counters']==f['training_work'] and
              r['initial']==m.read(root/'initial.json') and r['historical_arm_initial_parity_verified'] and
              not r['oracle_assisted_correspondence'] and r['geometry']=='Gate22-L1' and
              r['backend']==f['backend'] and r['diffuse_white_in_objective'] and
              [x['step'] for x in r['saved_endpoints']]==list(m.STEPS),'Incomplete practical history')
    m.require(r['initial']==f['ambient_initial'] and r['policy']==m.original.g13.POLICY,'Initial state or objective changed')
    m.require(r['effective_shader']==dict(m.original.g16.SHADER,illumination_mode='learned_native') and
              r['effective_lighting']=='original A directional outer_light MLP' and
              r['indirect_illumination']=='identically zero' and r['research_G_handoff_admitted'] and
              r['physical_tensor_admission']['passed'] and r['paired_initial_gate']['passed'] and
              r['native_reference_gate']['passed'] and r['native_reference_gate']['precision_adequate'] and
              r['trainable_parameters']['outer_light']==151814 and r['trainable_parameters']['inner_light']==0 and
              r['elapsed_seconds']<8940 and r['resources']['host_peak_RSS']<64*1024**3,
              'Practical native admission, lighting, parameter or resource evidence differs')
    m.require(sorted(x.name for x in root.glob('checkpoint-*.pth'))==[f'checkpoint-{s:05d}.pth' for s in m.STEPS[1:]] and
              set(r['outputs'])=={x.relative_to(root).as_posix() for x in root.rglob('*') if x.is_file() and
                                  x.name not in ('recovery.json','progress.json')} and
              sum(x['bytes'] for x in r['outputs'].values())<8*1024**3,
              'Checkpoint inventory, artifact inventory or storage cap differs')
    if check_files:
        for name,value in r['outputs'].items():m.check(root/name,value)
    m.require(m.digest(root/'photometric-indices.u32le')==f['index_sha256'],'Actual index stream changed')
    rows=[json.loads(x) for x in (root/'training.jsonl').read_text().splitlines()]
    m.require(len(rows)==10000 and [x['completed_updates'] for x in rows]==list(range(1,10001)) and
              sum('gradient_interactions' in x for x in rows)==6,'Incomplete optimizer or gradient history')
    for name in ('sampling-tapes.jsonl','gaussian-tapes.jsonl'):
        samples=[json.loads(x) for x in (root/name).read_text().splitlines()]
        m.require([x['step'] for x in samples]==list(range(10000)),'Sampling ledger incomplete')
    state=m.numeric(root/'step-10000/outer-light-state.npz')
    m.require(numeric_state_hash(state)==r['learned_light_witnesses'][-1]['outer_sha256'],'Numeric light state changed')
    return r


def truth(f,p,c,view):
    group='fitting' if str(c) in f['splits']['train'] else 'rasters'
    z=m.numeric(m.check(p['audit']/group/f'{c}.npz',f['audit_files'][f'{group}/{c}.npz']))
    ids=view['pixel_indices'];valid=z['valid'][ids]
    labels=m.numeric(m.check(p['oracle']/f'labels/{c}.npz',f['truth_files'][f'labels/{c}.npz']))
    selected=ids[valid];ix=np.searchsorted(labels['pixel_indices'],selected)
    np.testing.assert_array_equal(labels['pixel_indices'][ix],selected)
    vertices,_=m.original.g13.g.mesh_arrays(m.check(p['oracle']/'mesh.ply',f['truth_files']['mesh.ply']))
    bounds=np.stack([vertices.min(0),vertices.max(0)]).astype(float)
    actual=m.original.g13.g.analytic(view['position'][valid],view['normals'][valid],bounds)
    receiving={k:np.zeros((len(ids),*v.shape[1:]),v.dtype) for k,v in actual.items()}
    for k,v in actual.items():receiving[k][valid]=v
    axis=np.cos(labels['theta_major'][ix])[:,None]*labels['T'][ix]+np.sin(labels['theta_major'][ix])[:,None]*labels['B'][ix]
    d=dict(pixel_indices=selected,normals=view['normals'][valid],axis=actual['axis'],Q_world=actual['Q'],
        widths_major_minor=actual['widths_major_minor'],color=actual['color'],metallic=actual['metallic'],
        oracle_normals=labels['normals'][ix],oracle_Q=labels['Q_world'][ix],oracle_widths=labels['widths_major_minor'][ix],
        oracle_axis=axis,oracle_color=labels['color'][ix],oracle_metallic=labels['metallic'][ix])
    return receiving,valid,d


def verify_phase(f,args,p,batch,phase):
    m.require(sum(x.stat().st_size for x in batch.rglob('*') if x.is_file())<f['resources']['batch_bytes'],
              'Complete batch output cap exceeded')
    r=m.phase_receipt(f,args,batch,phase)
    m.require((batch/f'{phase}-exit-code.txt').read_text().strip()=='0' and
              (batch/f'{phase}-container-absent.txt').read_text().strip()=='absent','Missing host completion/cleanup')
    if phase==m.ARM:
        return training_receipt(f,args,batch/phase,True)
    if phase=='compatibility':
        from benchmarks.neural_observation_e16 import compatibility
        z=m.numeric(batch/phase/'native-components.npz');ref=m.numeric(batch/'reference/compatibility.npz')
        values=z['components']
        gate=compatibility(values[:,:,2],ref['components'][1,:,0,2],
                           abs(ref['components'][1,:,0,2]-ref['components'][0,:,0,2]),.001,.02)
        for key,value in gate.items():
            if isinstance(value,float):np.testing.assert_allclose(value,r['gate'][key],rtol=2e-12,atol=1e-15)
            else:m.require(value==r['gate'][key],'Compatibility gate decision changed')
        m.require(gate['passed'] and gate['precision_adequate'] and
                  r['counters']==f['compatibility_work'] and r['scope']['RNG_and_modes_restored'],
                  'Isolated native gate replay failed')
    elif phase=='reference':
        from experiments.render_bell_practical_joint_gate23 import merge,oracle_view
        def replay(case,pixels,previous,cap):
            def fetch(ids,n,kind):
                return m.numeric(batch/phase/f'{case}-{kind}-{n}.npz')
            return reference.paired(pixels,fetch,('truth',),previous,cap)
        panel=np.asarray(f['compatibility_panel']['pixel_ids'])
        state,refined,_=replay('compatibility',panel,0,24)
        m.require(refined==r['compatibility']['refined'],'Compatibility refinement changed')
        saved=m.numeric(batch/phase/'compatibility.npz')
        for key,value in state.items():np.testing.assert_array_equal(value,saved[key])
        previous=0
        for c in f['splits']['held_view_nvs']:
            pixels=oracle_view(f,p,int(c))['pixel_indices']
            old=m.numeric(m.check(p['third']/f'third-camera-{c}.npz',f['third_files'][f'third-camera-{c}.npz']))
            old=dict(old,components=old['components'][:,:,0:1])
            patch,refined,_=replay(f'third-{c}',np.setdiff1d(pixels,old['pixels']),previous,128)
            previous+=len(refined)
            m.require(refined==r['third'][c]['refined'],'Third-light refinement changed')
            assembled=merge(old,patch,pixels);saved=m.numeric(batch/phase/f'third-camera-{c}.npz')
            for key,value in assembled.items():np.testing.assert_array_equal(value,saved[key])
        refined_count=len(r['compatibility']['refined'])+sum(len(x['refined']) for x in r['third'].values())
        work=(24+330)*sum(n*n for n in m.original.g15.BASE)+refined_count*sum(n*n for n in m.original.g15.HIGH)
        m.require(r['counters']==dict(independent_shadow_directions=work,independent_BRDF_point_directions=work),
                  'Reference work replay differs')
        for c in f['splits']['held_view_nvs']:
            z=m.numeric(batch/phase/f'third-camera-{c}.npz')
            gates=reference.convergence(z,('truth',))['truth']
            m.require(all(x['passed'] for x in gates.values()),'Assembled third truth failed convergence')
            old=m.numeric(p['third']/f'third-camera-{c}.npz');rows=np.searchsorted(z['pixels'],old['pixels'])
            np.testing.assert_array_equal(z['components'][:,rows],old['components'][:,:,0:1])
        z=m.numeric(batch/phase/'compatibility.npz')
        m.require(all(x['passed'] for x in reference.convergence(z,('truth',))['truth'].values()),'Compatibility reference convergence')
    else:
        m.require(r['light_reload']['passed'] and r['light_reload']['input_directions']==32768,'Light reload check failed')
        used=set();shadow=BRDF=component=visible=0
        for c in f['splits']['held_view_nvs']:
            v=m.view(f,p,int(c))
            def fetch(ids,n,kind):
                name=f'{c}-{kind}-{n}.npz';used.add(name)
                value=m.numeric(batch/phase/name)
                nonlocal visible
                visible+=int(value['visibility'].sum())
                return value
            state,refined,gates=solve(v['pixel_indices'],fetch,m.ROLES,
                sum(len(r['views'][k]['refined']) for k in f['splits']['held_view_nvs'][:f['splits']['held_view_nvs'].index(c)]),128)
            saved=m.numeric(batch/phase/f'camera-{c}.npz')
            support=m.numeric(batch/phase/f'camera-{c}-support.npz')
            _,defined,_=truth(f,p,int(c),v)
            np.testing.assert_array_equal(defined,support['true_defined'])
            np.testing.assert_array_equal(v['pixel_indices'],support['pixels'])
            m.require((saved['components'][:,:,3:][:,~defined]==0).all(),'Undefined receiving truth was assigned radiance')
            base=sum(n*n for n in m.original.g15.BASE);high=sum(n*n for n in m.original.g15.HIGH)
            directions=len(v['pixel_indices'])*base+len(refined)*high
            true_directions=int(defined.sum())*base+int(defined[np.searchsorted(v['pixel_indices'],refined)].sum())*high
            shadow+=directions;BRDF+=directions+true_directions;component+=3*directions+2*true_directions
            for key,value in state.items():np.testing.assert_array_equal(value,saved[key])
            m.require(refined==r['views'][c]['refined'] and all(g['passed'] for a in gates.values() for g in a.values()),'Held paired refinement replay')
        expected=dict(shadow_directions=shadow,BRDF_point_directions=BRDF,
                      component_point_directions=component,analytic_environment_point_directions=2*shadow,
                      learned_environment_point_directions=visible)
        m.require(expected==r['counters'],'Held actual work replay differs')
        m.require(r['light_reload']['maximum_absolute']<=2e-5 and r['light_reload']['relative_L2']<=2e-6,
                  'Numeric light reload precision gate failed')
    return r


def full_truth(f,p,batch,c,light):
    from experiments.render_bell_practical_joint_gate23 import merge
    if light=='third':return m.numeric(batch/'reference'/f'third-camera-{c}.npz')
    old=m.numeric(m.check(p['l1']/f'camera-{c}.npz',f['l1_files'][f'camera-{c}.npz']))
    patch=m.numeric(m.check(p['acquisition']/f'patches/{c}.npz',f['acquisition_files'][f'patches/{c}.npz']))
    return merge(old,patch,np.sort(np.r_[old['pixels'],patch['pixels']]))


def scores(a,b):
    diff=a-b;MSE=float(np.mean(diff**2));norm=float(np.linalg.norm(b))
    return dict(RMSE=float(np.sqrt(MSE)),relative_L2=float(np.linalg.norm(diff)/norm) if norm>0 else None,
                PSNR_unit_linear=float(-10*np.log10(MSE)) if MSE>0 else None)


def residual_sums(prediction,target):
    """Sufficient statistics for pooling unequal camera supports in linear RGB."""
    prediction=np.asarray(prediction,dtype=np.float64);target=np.asarray(target,dtype=np.float64)
    m.require(prediction.shape==target.shape and prediction.ndim==2 and prediction.shape[1]==3 and
              np.isfinite(prediction).all() and np.isfinite(target).all(),'Invalid pooled RGB arrays')
    return dict(points=len(target),scalars=target.size,
                residual_squared_sum=float(np.sum((prediction-target)**2)),
                target_squared_sum=float(np.sum(target**2)))


def pool_scores(parts):
    sums={key:sum(part[key] for part in parts) for key in
          ('points','scalars','residual_squared_sum','target_squared_sum')}
    return dict(sums,RMSE=float(np.sqrt(sums['residual_squared_sum']/sums['scalars'])) if sums['scalars'] else None,
                relative_L2=float(np.sqrt(sums['residual_squared_sum']/sums['target_squared_sum']))
                    if sums['target_squared_sum']>0 else None)


def interaction_sums(geometry,material,light):
    values={name:np.asarray(value,dtype=np.float64) for name,value in
            (('geometry',geometry),('material',material),('light',light))}
    m.require(all(value.shape==values['geometry'].shape and value.ndim==2 and value.shape[1]==3 and
                  np.isfinite(value).all() for value in values.values()),'Invalid interaction support')
    values['total']=values['geometry']+values['material']+values['light']
    result=dict(points=len(geometry),scalars=values['total'].size)
    result.update({name+'_squared_sum':float(np.sum(value**2)) for name,value in values.items()})
    result.update({a+'_'+b+'_cross_sum':float(2*np.sum(values[a]*values[b])) for a,b in
                   (('geometry','material'),('geometry','light'),('material','light'))})
    return result


def pool_interactions(parts):
    sums={key:sum(part[key] for part in parts) for key in parts[0]}
    names=('geometry','material','light','total')
    crosses=('geometry_material','geometry_light','material_light')
    return dict(sums,L2_norm={name:float(np.sqrt(sums[name+'_squared_sum'])) for name in names},
                RMSE={name:float(np.sqrt(sums[name+'_squared_sum']/sums['scalars']))
                      if sums['scalars'] else None for name in names},
                mean_cross={name:sums[name+'_cross_sum']/sums['scalars'] if sums['scalars'] else None for name in crosses},
                squared_norm_closure=sums['total_squared_sum']-sum(sums[name+'_squared_sum'] for name in names[:-1])-
                    sum(sums[name+'_cross_sum'] for name in crosses))


def analyze(f,args,p,batch):
    from experiments.render_bell_practical_joint_gate23 import oracle_view
    out=batch/'analysis';out.mkdir()
    receipt=training_receipt(f,args,batch/m.ARM,True)
    roots=batch/m.ARM
    records=[]
    for step in m.STEPS:
        for c in f['panel']:
            view=m.view(f,p,int(c));_,eligible,d=truth(f,p,int(c),view)
            name=f'step-{step:05d}/camera-{c}/materials.npz'
            a=m.numeric(m.check(roots/name,receipt['outputs'][name]))
            a=dict(a,hit_mask=np.isin(np.arange(128**2),d['pixel_indices']).reshape(128,128))
            values,q=physical(a,d)
            save(out/f'physical-{step}-{c}.npz',dict(pixel_indices=d['pixel_indices'],**values))
            records.append(dict(step=step,camera=c,split='fitting' if c in f['splits']['train'] else 'validation' if c=='58' else 'held',
                valid_physical=len(d['pixel_indices']),positive_predictions=len(view['pixel_indices']),
                Q_median=float(np.median(values['Q_source'])),Q_p95=float(np.quantile(values['Q_source'],.95)),
                Q_p99=float(np.quantile(values['Q_source'],.99)),major_bias=float(values['source_major_bias'].mean()),
                minor_bias=float(values['source_minor_bias'].mean()),major_MAE=float(values['source_major_error'].mean()),
                minor_MAE=float(values['source_minor_error'].mean()),receiving_Q_median=float(np.median(values['Q_receiving'])),
                eligible_orientation=int(values['source_orientation_eligible'].sum()),
                orientation_p95=float(np.quantile(values['orientation_source'][values['source_orientation_eligible']],.95))
                    if values['source_orientation_eligible'].any() else None,
                base_color_MAE=float(values['source_color_error'].mean()),metallic_MAE=float(values['source_metallic_error'].mean())))
    with (out/'physical-trajectories.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator='\n');writer.writeheader();writer.writerows(records)
    contrasts=[];lighting=[];pooled_rgb={};pooled_interactions={key:[] for key in ('diffuse','specular','RGB')}
    for c in f['splits']['held_view_nvs']:
        view=m.view(f,p,int(c));z=m.numeric(batch/'held'/f'camera-{c}.npz')
        defined=m.numeric(batch/'held'/f'camera-{c}-support.npz')['true_defined']
        ids=view['pixel_indices'];refids=oracle_view(f,p,int(c))['pixel_indices']
        for light,roles in [('L1',(0,1,3)),('third',(2,4))]:
            target=full_truth(f,p,batch,c,light)
            full=np.zeros((2,128**2,3,3));full[:,target['pixels']]=target['components'][:,:,0]
            for role in roles:
                support=np.ones(len(ids),bool) if role<3 else defined
                pred=np.zeros((2,128**2,3,3));pred[:,ids]=z['components'][:,:,role]
                for scope,select in [('positive_geometry',ids[support]),('common_physical',ids[defined]),
                    ('oracle_foreground',target['pixels']),('foreground_union',np.union1d(ids,target['pixels'])),
                    ('full_raster',np.arange(128**2))]:
                    if role>=3 and scope in ('full_raster','oracle_foreground','foreground_union'):continue
                    row=dict(camera=c,light=light,role=m.ROLES[role],scope=scope,count=len(select))
                    for k,key in enumerate(('diffuse','specular','RGB')):
                        score=scores(pred[1,select,k],full[1,select,k])
                        pooled_rgb.setdefault((light,m.ROLES[role],scope,key),[]).append(
                            residual_sums(pred[1,select,k],full[1,select,k]))
                        row.update({key+'_'+name:value for name,value in score.items()})
                        row[key+'_prediction_grid_RMSE']=float(np.sqrt(np.mean((pred[1,select,k]-pred[0,select,k])**2)))
                        row[key+'_target_grid_RMSE']=float(np.sqrt(np.mean((full[1,select,k]-full[0,select,k])**2)))
                        row[key+'_grid_delta_RMSE']=float(np.sqrt(np.mean(((pred[1,select,k]-full[1,select,k])-
                                                                 (pred[0,select,k]-full[0,select,k]))**2)))
                    contrasts.append(row)
        # Fixed material/light substitution interaction on valid physical correspondence.
        target=full_truth(f,p,batch,c,'L1');ix=np.searchsorted(target['pixels'],ids[defined])
        g=target['components'][1,ix,0,2];a=z['components'][1,defined]
        material=a[:,1,2]-a[:,3,2];illum=a[:,0,2]-a[:,1,2];geometry=a[:,3,2]-g
        for k,key in enumerate(('diffuse','specular','RGB')):
            oracle=target['components'][1,ix,0,k]
            pooled_interactions[key].append(interaction_sums(a[:,3,k]-oracle,a[:,1,k]-a[:,3,k],a[:,0,k]-a[:,1,k]))
        lighting.append(dict(camera=c,points=len(g),material_light_cross=float(2*np.mean(material*illum)),
            geometry_light_cross=float(2*np.mean(geometry*illum)),
            geometry_material_cross=float(2*np.mean(geometry*material)),estimated_vs_true_L1_gain=float(
                np.linalg.norm(a[:,1,2]-g)/max(np.linalg.norm(a[:,0,2]-g),1e-15))))
    with (out/'independent-RGB.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(contrasts[0]),lineterminator='\n');writer.writeheader();writer.writerows(contrasts)
    pooled_rows=[dict(light=light,role=role,scope=scope,component=component,cameras=len(parts),**pool_scores(parts))
                 for (light,role,scope,component),parts in pooled_rgb.items()]
    pooled_crosses={key:pool_interactions(parts) for key,parts in pooled_interactions.items()}
    m.write(out/'pooled-independent-RGB.json',dict(camera_ids=f['splits']['held_view_nvs'],metrics=pooled_rows,
        definition='RMSE=sqrt(sum residual squared / sum scalar count); relative L2=sqrt(sum residual squared / sum target squared)'))
    m.write(out/'pooled-residual-interactions.json',dict(light='L1',scope='common_physical',components=pooled_crosses,
        geometry='true receiving material / L1 minus true oracle / L1',
        material='recovered / L1 minus true receiving material / L1',
        illumination='recovered / estimated minus recovered / L1',
        cross_definition='2 * summed componentwise inner product; means divide by pooled scalar count',
        interpretation='Ordered residual identities and interacting cross terms, not independent additive causal effects'))
    light=m.numeric(roots/'step-10000/illumination.npz')
    from experiments.bell_tensor_gate16_v2 import reference_map
    truth_light=reference_map(light['directions'],f['lights']['L1'])
    weight=np.linalg.norm(light['directions'][...,:2],axis=-1)[...,None]
    actual=light['linear_RGB'];gain=float((actual*truth_light*weight).sum()/max((actual*actual*weight).sum(),1e-30))
    illumination=dict(raw=scores(actual*np.sqrt(weight),truth_light*np.sqrt(weight)),
                      aligned=scores(actual*gain*np.sqrt(weight),truth_light*np.sqrt(weight)),gain=gain,
                      raw_spherical_RMSE=float(np.sqrt((((actual-truth_light)**2)*weight).sum()/(3*weight.sum()))),
                      aligned_spherical_RMSE=float(np.sqrt((((actual*gain-truth_light)**2)*weight).sum()/(3*weight.sum()))),
                      spherical_RGB_mean=((actual*weight).sum((0,1))/weight.sum()).tolist())
    m.write(out/'summary.json',dict(protocol=m.PROTOCOL,primary_step=10000,physical=records,
        independent=contrasts,pooled_independent=pooled_rows,interactions=lighting,
        pooled_residual_interactions=pooled_crosses,illumination=illumination,
        support=f['support'],complete_recipe_comparison=True,geometry_isolated=False))
    pooled_metrics(f,batch,out)
    compare_and_cohorts(f,p,batch,out)
    figures(out,records,contrasts)
    endpoint_report(f,p,batch,out,receipt,illumination)
    m.write(out/'artifact-manifest.json',dict(files={x.name:m.item(x) for x in out.iterdir() if x.is_file()},
        training_receipt=m.item(roots/'recovery.json'),held_receipt=m.item(batch/'held/receipt.json')))
    m.require(sum(x.stat().st_size for x in batch.rglob('*') if x.is_file())<f['resources']['batch_bytes'],
              'Final batch output cap exceeded')


def pooled_metrics(f,batch,out):
    pooled={}
    for step in m.STEPS:
        pooled[str(step)]={}
        for split,cameras in (('fitting',f['splits']['train']),('validation',f['splits']['validation']),('held',f['splits']['held_view_nvs'])):
            arrays=[m.numeric(out/f'physical-{step}-{c}.npz') for c in cameras]
            values={k:np.concatenate([a[k] for a in arrays]) for k in arrays[0] if k!='pixel_indices'}
            result={k:distribution(values[k]) for k in ('Q_source','Q_receiving','major_error','minor_error',
                'source_major_error','source_minor_error','source_major_bias','source_minor_bias','gap','source_color_error','source_metallic_error')}
            eligible=values['source_orientation_eligible']
            result['source_orientation']=distribution(values['orientation_source'][eligible])
            result['source_orientation_eligible']=int(eligible.sum())
            pooled[str(step)][split]=result
    m.write(out/'pooled-physical.json',pooled)
    rows=[json.loads(line) for line in (batch/m.ARM/'training.jsonl').read_text().splitlines()]
    gradients=[dict(step=r['completed_updates'],interactions=r['gradient_interactions']) for r in rows if 'gradient_interactions' in r]
    m.write(out/'gradient-diagnostics.json',dict(probes=gradients,
        interpretation='Local component gradients are descriptive; their magnitudes do not establish a final-recovery mechanism'))
    with (out/'training-trajectory.csv').open('x',newline='') as stream:
        names=['step','RGB_loss','RGB_excess_above_floor','material_prior','diffuse_white_prior','mx_mean','my_mean','metallic_mean','preclip_gradient_l2']
        writer=csv.DictWriter(stream,fieldnames=names,lineterminator='\n');writer.writeheader()
        for r in rows:
            writer.writerow(dict(step=r['completed_updates'],RGB_excess_above_floor=r['RGB_loss']-.001,
                **{k:r[k] for k in names if k not in ('step','RGB_excess_above_floor')}))


def archived_physical(f,p,which,c):
    root=Path(f['comparators'][which]['root'])
    r=m.read(m.check(root/'recovery.json',f['comparator_receipts'][which]))
    name=f'step-10000/camera-{c}/materials.npz'
    a=m.numeric(m.check(root/name,r['outputs'][name]));ids=np.flatnonzero(a['hit_mask'])
    labels=m.numeric(m.check(p['oracle']/f'labels/{c}.npz',f['truth_files'][f'labels/{c}.npz']))
    ix=np.searchsorted(labels['pixel_indices'],ids);np.testing.assert_array_equal(labels['pixel_indices'][ix],ids)
    normal=a['normal'][a['hit_mask']];position=a['position'][a['hit_mask']]
    vertices,_=m.original.g13.g.mesh_arrays(p['oracle']/'mesh.ply')
    receiving=m.original.g13.g.analytic(position,normal,np.stack([vertices.min(0),vertices.max(0)]).astype(float))
    axis=np.cos(labels['theta_major'][ix])[:,None]*labels['T'][ix]+np.sin(labels['theta_major'][ix])[:,None]*labels['B'][ix]
    d=dict(pixel_indices=ids,normals=normal,axis=receiving['axis'],Q_world=receiving['Q'],
        widths_major_minor=receiving['widths_major_minor'],color=receiving['color'],metallic=receiving['metallic'],
        oracle_normals=labels['normals'][ix],oracle_Q=labels['Q_world'][ix],oracle_widths=labels['widths_major_minor'][ix],
        oracle_axis=axis,oracle_color=labels['color'][ix],oracle_metallic=labels['metallic'][ix])
    return ids,physical(a,d)[0]


def compare_and_cohorts(f,p,batch,out):
    pairs=[];cohorts=[];native_difference=[]
    for c in f['splits']['held_view_nvs']:
        actual=m.numeric(out/f'physical-10000-{c}.npz')
        for method in f['comparators']:
            ids,previous=archived_physical(f,p,method,c)
            common=np.intersect1d(ids,actual['pixel_indices'])
            a=np.searchsorted(actual['pixel_indices'],common);b=np.searchsorted(ids,common)
            eligible=actual['source_orientation_eligible'][a]&previous['source_orientation_eligible'][b]
            for label,value,index in [('practical',actual,a),(method,previous,b)]:
                pairs.append(dict(camera=c,comparison=method,method=label,count=len(common),
                    Q_median=float(np.median(value['Q_source'][index])),
                    Q_p95=float(np.quantile(value['Q_source'][index],.95)),
                    Q_p99=float(np.quantile(value['Q_source'][index],.99)),
                    major_MAE=float(value['source_major_error'][index].mean()),
                    minor_MAE=float(value['source_minor_error'][index].mean()),
                    major_bias=float(value['source_major_bias'][index].mean()),minor_bias=float(value['source_minor_bias'][index].mean()),
                    common_orientation_count=int(eligible.sum()),orientation_p95=float(np.quantile(
                        value['orientation_source'][index][eligible],.95)) if eligible.any() else None))
        view=m.view(f,p,int(c));ids=view['pixel_indices']
        fields=m.numeric(batch/'held'/f'camera-{c}.npz');prediction=fields['components'][1,:,0]
        target=full_truth(f,p,batch,c,'L1');truth_rgb=np.zeros((128**2,3,3));truth_rgb[target['pixels']]=target['components'][1,:,0]
        residual=prediction-truth_rgb[ids];error=(residual[:,2]**2).mean(1)
        audit=m.numeric(p['audit']/f'rasters/{c}.npz')
        common=audit['common'][ids];distance=np.full(len(ids),np.nan);angle=np.full(len(ids),np.nan)
        distance[common]=np.linalg.norm(audit['reconstructed_position'][ids[common]].astype(float)-
                                        audit['oracle_position'][ids[common]],axis=1)
        angle[common]=np.degrees(np.arccos(np.clip((audit['reconstructed_normal'][ids[common]]*
                                                   audit['oracle_normal'][ids[common]]).sum(1),-1,1)))
        groups=dict(valid_source=audit['valid'][ids],invalid_common=common&~audit['valid'][ids],excess=~audit['oracle_hit'][ids],
            grazing=common&(np.minimum((view['normals']*view['outgoing']).sum(1),
                     (audit['oracle_normal'][ids]*view['outgoing']).sum(1))<.1))
        for low,high in ((0,5),(5,15),(15,30),(30,181)):
            groups[f'normal_{low}_{high}']=common&(angle>=low)&(angle<high)
        for low,high in ((0,.002),(.002,.005),(.005,.02),(.02,10)):
            groups[f'displacement_{low}_{high}']=common&(distance>=low)&(distance<high)
        _,valid,defined=truth(f,p,int(c),view)
        source_gap=m.original.g13.old.gap(defined['oracle_widths'])
        near=np.zeros(len(ids),bool);near[valid]=source_gap<.1;groups['near_isotropic_source']=near
        inc=m.numeric(m.check(p['audit']/f'incident-{c}.npz',f['audit_files'][f'incident-{c}.npz']))
        index=np.searchsorted(ids,inc['ids']);np.testing.assert_array_equal(ids[index],inc['ids'])
        horizon=(inc['facing'][0]^inc['facing'][1]).any(1)
        vis=((inc['visible'][0]^inc['visible'][1])&inc['facing'].all(0)).any(1)
        for name,select in [('incident_horizon_difference',horizon),('incident_visibility_difference',vis),
                            ('incident_panel',np.ones(len(index),bool))]:
            mask=np.zeros(len(ids),bool);mask[index[select]]=True;groups[name]=mask
        for name,mask in groups.items():
            physical_ids=np.isin(actual['pixel_indices'],ids[mask])
            cohorts.append(dict(camera=c,cohort=name,photometric_count=int(mask.sum()),
                RGB_RMSE=float(np.sqrt(error[mask].mean())) if mask.any() else None,
                physical_count=int(physical_ids.sum()),Q_median=float(np.median(actual['Q_source'][physical_ids])) if physical_ids.any() else None,
                Q_p95=float(np.quantile(actual['Q_source'][physical_ids],.95)) if physical_ids.any() else None))
        draws=m.numeric(batch/m.ARM/f'native-draws/step-10000-camera-{c}.npz')['draws'][:,:,[1,2,0]]
        mean=draws.mean(0);se=draws.std(0,ddof=1)/np.sqrt(8)
        for j,name in enumerate(('diffuse','specular','RGB')):
            native_difference.append(dict(camera=c,component=name,**scores(mean[:,j],prediction[:,j]),
                native_SE_RMS=float(np.sqrt(np.mean(se[:,j]**2))),
                independent_grid_delta_RMS=float(np.sqrt(np.mean((fields['components'][1,:,0,j]-
                                                                 fields['components'][0,:,0,j])**2)))))
    for name,data in [('paired-controls.csv',pairs),('geometry-cohorts.csv',cohorts),('native-independent.csv',native_difference)]:
        with (out/name).open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]),lineterminator='\n');writer.writeheader();writer.writerows(data)


def figures(out,records,contrasts):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(11,3),constrained_layout=True)
    for key,ax in zip(('Q_median','Q_p95','minor_MAE'),axes):
        for split in ('fitting','validation','held'):
            points=[]
            for step in m.STEPS:
                rows=[x[key] for x in records if x['split']==split and x['step']==step]
                points.append(np.mean(rows))
            ax.plot(m.STEPS,points,'-o',label=split)
        ax.set(xlabel='Updates',ylabel=key);ax.grid(alpha=.2)
    axes[0].legend();fig.savefig(out/'physical-trajectories.pdf');plt.close(fig)


def endpoint_report(f,p,batch,out,receipt,illumination):
    """Saved-array figures and descriptive conclusions, with explicit support limits."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from experiments.bell_tensor_gate16_v2 import reference_map
    light_rows=[]
    for step in m.STEPS:
        z=m.numeric(batch/m.ARM/f'step-{step:05d}/illumination.npz')
        truth_light=reference_map(z['directions'],f['lights']['L1'])
        weight=np.linalg.norm(z['directions'][...,:2],axis=-1)[...,None]
        actual=z['linear_RGB'];gain=float((actual*truth_light*weight).sum()/max((actual*actual*weight).sum(),1e-30))
        denominator=max(float((truth_light**2*weight).sum()),1e-30)
        light_rows.append(dict(step=step,gain=gain,raw_relative_L2=float(np.sqrt(((actual-truth_light)**2*weight).sum()/denominator)),
            aligned_relative_L2=float(np.sqrt(((gain*actual-truth_light)**2*weight).sum()/denominator)),
            spherical_RGB_mean=((actual*weight).sum((0,1))/weight.sum()).tolist()))
    m.write(out/'illumination-trajectories.json',light_rows)
    # Shared scales across all five cameras; displays never alter metric radiometry.
    targets={c:full_truth(f,p,batch,c,'L1') for c in f['splits']['held_view_nvs']}
    display_white=float(np.quantile(np.concatenate([z['components'][1,:,0,2].reshape(-1) for z in targets.values()]),.99))
    all_errors=[];panels={}
    for c,z in targets.items():
        view=m.view(f,p,int(c));ids=view['pixel_indices']
        truth_rgb=np.zeros((128**2,3));truth_rgb[z['pixels']]=z['components'][1,:,0,2]
        pred=np.zeros_like(truth_rgb);native=m.numeric(batch/'held'/f'camera-{c}.npz')
        pred[ids]=native['components'][1,:,0,2]
        err=np.sqrt(np.mean((pred-truth_rgb)**2,axis=1));all_errors.append(err)
        panels[c]=(truth_rgb,pred,err,native,ids)
    error_scale=max(float(np.quantile(np.concatenate(all_errors),.99)),1e-12)
    for c,(target,pred,error,native,ids) in panels.items():
        fig,axes=plt.subplots(1,4,figsize=(12,3),constrained_layout=True)
        for ax,value,title in zip(axes[:2],(target,pred),('Oracle true / L1','Practical recovered / estimated light')):
            ax.imshow(np.clip(value.reshape(128,128,3)/max(display_white,1e-12),0,1)**(1/2.2));ax.set_title(title)
        im=axes[2].imshow(error.reshape(128,128),vmin=0,vmax=error_scale,cmap='magma');axes[2].set_title('Linear RGB RMSE')
        support=np.zeros(128**2);support[targets[c]['pixels']]=1;support[ids]+=2
        axes[3].imshow(support.reshape(128,128),vmin=0,vmax=3,cmap='viridis');axes[3].set_title('Oracle / reconstructed support')
        for ax in axes:ax.axis('off')
        fig.colorbar(im,ax=axes[2],shrink=.7);fig.savefig(out/f'held-camera-{c}.pdf');plt.close(fig)
        values=m.numeric(out/f'physical-10000-{c}.npz')
        fig,axes=plt.subplots(1,4,figsize=(12,3),constrained_layout=True)
        for ax,key,title,low,high in zip(axes,('major_predict','minor_predict','Q_source','gap'),
                ('Major width','Minor width','Source Q relative error','Normalized anisotropy gap'),
                (0,0,0,0),(1,1,2,1)):
            image=np.full(128**2,np.nan);image[values['pixel_indices']]=values[key]
            im=ax.imshow(image.reshape(128,128),vmin=low,vmax=high,cmap='viridis');ax.set_title(title);ax.axis('off')
            fig.colorbar(im,ax=ax,shrink=.7)
        fig.savefig(out/f'material-camera-{c}.pdf');plt.close(fig)
        # Specular comparisons use one shared scale across both conditions.
        spec_target=np.zeros((128**2,3));spec_target[targets[c]['pixels']]=targets[c]['components'][1,:,0,1]
        spec_pred=np.zeros_like(spec_target);spec_pred[ids]=native['components'][1,:,0,1]
        fig,axes=plt.subplots(1,2,figsize=(6,3),constrained_layout=True)
        for ax,image,title in zip(axes,(spec_target,spec_pred),('Oracle specular / L1','Recovered specular / estimated')):
            ax.imshow(np.clip(image.reshape(128,128,3)/max(display_white,1e-12),0,1)**(1/2.2));ax.set_title(title);ax.axis('off')
        fig.savefig(out/f'specular-camera-{c}.pdf');plt.close(fig)
    pooled=m.read(out/'pooled-physical.json')['10000']['held']
    phases={phase:m.read(batch/phase/('recovery.json' if phase==m.ARM else 'receipt.json')) for phase in m.PHASES}
    m.write(out/'execution-costs.json',dict(phases={k:{name:v[name] for name in
        ('counters','elapsed_seconds','duration_seconds','peak_output_bytes','output_bytes') if name in v} for k,v in phases.items()},
        exposure_budget=5120000,fitting_observations=491272,effective_passes=5120000/491272,
        output_bytes=sum(x.stat().st_size for x in batch.rglob('*') if x.is_file()),
        checkpoints=5,compatibility_isolated=True))
    lines=['# Gate 23 completed practical joint recovery','',
        'Primary endpoint: 10,000 updates. This is a complete-pipeline comparison; acquisition, geometry and support differ from Gates 19/20.',
        'Training retains excess hits and failed correspondences. Physical truth is reported only where defined.',
        '', 'Held physical distributions (source-transported Q):',json.dumps(pooled['Q_source'],sort_keys=True),
        '', 'Illumination:',json.dumps(illumination,sort_keys=True),
        '', 'Pooled independent component errors (sufficient statistics across all five held cameras):',
        json.dumps(m.read(out/'pooled-independent-RGB.json'),sort_keys=True),
        '', 'Pooled residual norms and interactions on identical common physical support:',
        json.dumps(m.read(out/'pooled-residual-interactions.json'),sort_keys=True),
        '', 'Use paired-controls.csv for identical-pixel, common-eligible orientation comparisons. RGB scores retain full-raster missing/excess support; true-material controls exclude undefined labels.',
        'The material, illumination and geometry residual cross terms describe interactions and are not an additive causal attribution.',
        'Gates 19/20 comparisons are whole-recipe evidence. Normal, displacement and visibility cohorts are associations.',
        'The Gate 22 image-mask geometry baseline remains fixed for the subsequent anisotropy-aware appearance investigation.',
        'Independent convergence uncertainty and native Monte Carlo uncertainty are reported separately.',
        'Scientific acceptance does not require favorable recovery. A researcher must assess these completed tables before the next execution.']
    (out/'RESULTS.md').write_text('\n\n'.join(lines)+'\n')
