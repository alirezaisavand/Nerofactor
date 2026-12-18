"""File-only verification and common-support physical/render comparisons."""
from pathlib import Path

import numpy as np

from benchmarks import bell_practical_joint_gate23 as m
from experiments import sphere_stage2_joint_plan as plan
from experiments import sphere_stage2_compatibility as compatibility
from experiments import sphere_stage2_held as held
from experiments import analyze_sphere_stage2_reference as audit
from experiments import bell_illumination_reference_gate15 as reference
from infrastructure.signatures import require


def verify_training(f,args,root):
    phase='Final-Ambient-Joint'
    require((root/(phase+'-exit-code.txt')).read_text().strip()=='0'
            and (root/(phase+'-container-absent.txt')).read_text().strip()=='absent','Incomplete material history')
    return plan.training_receipt(f,args,root/phase,True)


def verify_held(f,args,root):
    from experiments.cat_confirmation_render_gate18 import solve
    phase='held'
    receipt=m.read(root/phase/'receipt.json')
    require((root/(phase+'-exit-code.txt')).read_text().strip()=='0'
            and (root/(phase+'-container-absent.txt')).read_text().strip()=='absent'
            and all(receipt.get(k)==v for k,v in compatibility.identity(f,args,phase).items())
            and receipt['status']=='complete' and receipt['cleanup_verified']
            and receipt['optimizer_returns']==receipt['checkpoint_loads']==0,'Incomplete held history')
    for name,item in receipt['outputs'].items():
        m.check(root/phase/name,item)
    require(receipt['light_reload']['passed'] and receipt['light_reload']['maximum_absolute']<=2e-5
            and receipt['light_reload']['relative_L2']<=2e-6,'Held numeric light reload precision')
    base=sum(n*n for n in m.original.g15.BASE);high=sum(n*n for n in m.original.g15.HIGH)
    all_work=dict.fromkeys(f['held_work'],0)
    total=oracle_total=0
    for c in sorted(receipt['views'],key=int):
        saved=m.numeric(root/phase/f'camera-{c}.npz')
        field=m.numeric(root/phase/f'material-{c}.npz')
        np.testing.assert_array_equal(saved['pixels'],field['pixel_indices'])
        visible=0
        def fetch(ids,n,kind):
            nonlocal visible
            z=m.numeric(root/phase/f'{c}-{kind}-{n}.npz')
            visible+=int(z['visibility'].sum())
            return z
        state,refined,_=solve(saved['pixels'],fetch,held.ROLES,total,f['held_refinement_cap'])
        total+=len(refined)
        for name,a in state.items():
            np.testing.assert_array_equal(a,saved[name])
        require(refined==receipt['views'][c]['refined'],'Held refinement replay')
        defined=field['fixed_defined']
        require((saved['components'][:,~defined,3:]==0).all(),'Unmatched receiving truth')
        D=len(defined)*base+len(refined)*high
        F=int(defined.sum())*base+int(defined[np.searchsorted(saved['pixels'],refined)].sum())*high
        all_work['shadow_directions']+=D
        all_work['BRDF_point_directions']+=D+F
        all_work['analytic_environment_point_directions']+=2*D
        all_work['learned_environment_point_directions']+=visible
        all_work['component_point_directions']+=3*D+2*F
        all_work['material_predictor_points']+=len(defined)
        if f['oracle_reference_generation']:
            oracle=m.numeric(root/phase/f'oracle-{c}.npz')
            def oracle_fetch(ids,n,kind):
                return m.numeric(root/phase/f'oracle-{c}-{kind}-{n}.npz')
            state,refined,_=reference.paired(oracle['pixels'],oracle_fetch,('original','rotated'),oracle_total,128)
            oracle_total+=len(refined)
            for name,a in state.items():
                np.testing.assert_array_equal(a,oracle[name])
            D=len(oracle['pixels'])*base+len(refined)*high
            all_work['oracle_primary_rays']+=1024
            all_work['oracle_independent_shadow_directions']+=D
            all_work['oracle_independent_BRDF_point_directions']+=2*D
    require(all_work==receipt['counters'] and all(v<=f['held_work'][k] for k,v in all_work.items()),
            'Held work replay differs')
    return receipt


def score(a,b):
    d=a-b
    count=d.size
    ss=float(np.sum(d*d))
    denom=float(np.sum(b*b))
    return dict(scalars=count,SSE=ss,TSS=denom,RMSE=float(np.sqrt(ss/count)) if count else None,
                relative_L2=float(np.sqrt(ss/denom)) if denom else None)


def component_errors(a,b):
    return {k:score(a[:,i],b[:,i]) for i,k in enumerate(('diffuse','specular','RGB'))}


def interactions(geom,mat,light):
    total=geom+mat+light
    stacks=(geom,mat,light)
    squares=[float(np.sum(v*v)) for v in stacks]
    cross=[float(2*np.sum(stacks[i]*stacks[j])) for i,j in ((0,1),(0,2),(1,2))]
    return dict(scalars=total.size,squared_norms=squares,twice_inner_products=cross,
                total_squared=float(np.sum(total*total)),closure=float(abs(sum(squares)+sum(cross)-np.sum(total*total))))


def physical(z,oracle,rows,source_rows):
    from benchmarks.donut_relighting_gate6_v1 import tensor_from_axes
    from benchmarks import bell_material_geometry_gate13 as parent
    from experiments.sphere_stage2_material_inputs import material_labels

    n=z['normals'][rows]
    truth=material_labels(oracle['position'][source_rows],oracle['normals'][source_rows])
    require(truth['eligible'].all(),'Unqualified truth orientation')
    widths=np.tile([truth['ggx_major'],truth['ggx_minor']],(len(rows),1))
    Q_receiver=tensor_from_axes(widths,z['fixed_axis'][rows],n)
    Q_source=tensor_from_axes(widths,truth['major'],oracle['normals'][source_rows])
    Q=z['Q_world'][rows]
    R=parent.g.minimal_rotation(n,oracle['normals'][source_rows])
    moved=parent.g.rotate_tensor(Q,R)
    axis=np.einsum('nij,nj->ni',R,z['axis'][rows])
    pred=z['widths_major_minor'][rows]
    gap=(pred[:,0]**2-pred[:,1]**2)/(pred[:,0]**2+pred[:,1]**2)
    eligible=gap>=.1
    orientation=np.degrees(np.arccos(np.clip(abs((axis*truth['major']).sum(1)),0,1)))
    norm=lambda a:np.linalg.norm(a,axis=(1,2))
    return dict(Q_source=norm(moved-Q_source)/norm(Q_source),Q_receiving=norm(Q-Q_receiver)/norm(Q_receiver),
        major_width=pred[:,0],minor_width=pred[:,1],major_bias=pred[:,0]-widths[:,0],minor_bias=pred[:,1]-widths[:,1],
        ratio=pred[:,0]/pred[:,1],geometric_mean=np.sqrt(pred[:,0]*pred[:,1]),width_product=pred[:,0]*pred[:,1],
        rms_width=np.sqrt(np.mean(pred**2,axis=1)),gap=gap,orientation=orientation,orientation_eligible=eligible,
        color_mae=np.mean(abs(z['color'][rows]-truth['base_color']),axis=1),
        metallic_bias=z['metallic'][rows,0]-truth['metallicity'])


def analyze(f,args,root):
    from experiments.analyze_bell_material_geometry_gate13 import distribution
    results={}
    reports={}
    for arm in plan.ARMS:
        r=plan.receiver_plan(f,arm)
        reports[arm]=dict(training=verify_training(r,args,root/arm),held=verify_held(r,args,root/arm))
    analysis=Path(f['analysis_root'])
    truth_seal=m.read(analysis/'seal.json')
    require(m.item(analysis/'seal.json')==f['reference_seal'],'Detached reference seal')
    truth_audit=m.read(m.check(analysis/'radiometric-audit.json',truth_seal['radiometric_audit']))
    components_ok=truth_audit['component_closure_full_admitted'] and truth_audit['all_foreground_component_relative_L2_le_02']
    hdr=np.load(m.check(analysis/'hdr.npy',truth_seal['numeric_HDR']),allow_pickle=False)
    captures={a:root/a/'held' for a in plan.ARMS}
    physical_data={a:[] for a in plan.ARMS}
    render_data={a:[] for a in plan.ARMS}
    coverage={}
    own={a:[] for a in plan.ARMS}
    per_camera={a:{} for a in plan.ARMS}
    for c in plan.pair.HELD:
        oracle=m.numeric(captures['N-A']/f'view-{c}.npz')
        control=m.numeric(captures['N-A']/f'oracle-{c}.npz')
        cycle=m.numeric(m.check(analysis/'held-truth'/f'{c}.npz',truth_seal['held_numeric'][f'{c}.npz']))
        fields={a:m.numeric(captures[a]/f'material-{c}.npz') for a in plan.ARMS}
        maps={a:m.numeric(captures[a]/f'camera-{c}.npz') for a in plan.ARMS}
        ids=oracle['pixel_indices']
        for a in plan.ARMS:
            z=fields[a]
            ids=np.intersect1d(ids,z['pixel_indices'][z['fixed_defined']],assume_unique=True)
        valid_cycle=cycle['pixel_indices'][cycle['original_foreground']&cycle['rotated_foreground']]
        ids=np.intersect1d(ids,valid_cycle,assume_unique=True)
        coverage[str(c)]=dict(common=len(ids),oracle=len(oracle['pixel_indices']),
                              Cycles_foreground=len(valid_cycle),panel_pixels=len(cycle['pixel_indices']),
                              **{a:len(fields[a]['pixel_indices']) for a in plan.ARMS})
        for a in plan.ARMS:
            z=fields[a];own_ids=z['pixel_indices'];rows=np.searchsorted(cycle['pixel_indices'],own_ids)
            pred=maps[a]['components'][1]
            original=cycle['original_components'][rows];rotated=cycle['rotated_components'][rows]
            own[a].append(dict(pred=pred,original=original,rotated=rotated))
            coverage[str(c)][a+'_missing']=int(np.setdiff1d(valid_cycle,own_ids).size)
            coverage[str(c)][a+'_excess']=int(np.setdiff1d(own_ids,valid_cycle).size)
            coverage[str(c)][a+'_fixed_defined']=int(z['fixed_defined'].sum())
            per_camera[a][str(c)]=dict(own_estimated_vs_Cycles=score(pred[:,0,2],original[:,2]),
                  own_original_HDR_vs_Cycles=score(pred[:,1,2],original[:,2]),
                  own_rotated_HDR_vs_Cycles=score(pred[:,2,2],rotated[:,2]))
        if not len(ids):
            continue
        ref_rows=np.searchsorted(oracle['pixel_indices'],ids)
        target_rows=np.searchsorted(cycle['pixel_indices'],ids)
        for a in plan.ARMS:
            z=fields[a]
            rows=np.searchsorted(z['pixel_indices'],ids)
            values=physical(z,oracle,rows,ref_rows)
            physical_data[a].append(values)
            per_camera[a][str(c)].update(common_Q_source=distribution(values['Q_source']),
              common_Q_receiving=distribution(values['Q_receiving']),
              common_recovered_original=component_errors(maps[a]['components'][1,rows,1],control['components'][1,ref_rows,0]),
              common_recovered_rotated=component_errors(maps[a]['components'][1,rows,2],control['components'][1,ref_rows,1]))
            render_data[a].append(dict(pred=maps[a]['components'][1,rows],oracle=control['components'][1,ref_rows],
                Cycles_original=cycle['original_components'][target_rows],Cycles_rotated=cycle['rotated_components'][target_rows]))
    require(all(physical_data[a] for a in plan.ARMS),'No common qualified physical support')
    all_physical={a:{k:np.concatenate([x[k] for x in physical_data[a]]) for k in physical_data[a][0]}
                  for a in plan.ARMS}
    common_eligible=all_physical['N-A']['orientation_eligible']&all_physical['T-A']['orientation_eligible']
    for a in plan.ARMS:
        z=all_physical[a]
        numeric={k:distribution(v) for k,v in z.items() if k not in ('orientation','orientation_eligible')}
        numeric['individual_orientation']=distribution(z['orientation'][z['orientation_eligible']])
        numeric['common_eligible_orientation']=distribution(z['orientation'][common_eligible])
        r={k:np.concatenate([row[k] for row in render_data[a]]) for k in render_data[a][0]}
        p,o=r['pred'],r['oracle']
        model=dict(fixed_geometry_original=component_errors(p[:,3],o[:,0]),
                   fixed_geometry_rotated=component_errors(p[:,4],o[:,1]),
                   recovered_original=component_errors(p[:,1],o[:,0]),
                   recovered_rotated=component_errors(p[:,2],o[:,1]),
                   estimated=component_errors(p[:,0],o[:,0]))
        residual={k:interactions(p[:,3,i]-o[:,0,i],p[:,1,i]-p[:,3,i],p[:,0,i]-p[:,1,i])
                  for i,k in enumerate(('diffuse','specular','RGB'))}
        cross_family=dict(estimated_vs_Cycles_original=score(p[:,0,2],r['Cycles_original'][:,2]),
            HDR_original_vs_Cycles_original=score(p[:,1,2],r['Cycles_original'][:,2]),
            HDR_rotated_vs_Cycles_rotated=score(p[:,2,2],r['Cycles_rotated'][:,2]))
        if components_ok:
            cross_family['component_estimated_vs_Cycles_original']=component_errors(p[:,0],r['Cycles_original'])
            cross_family['component_HDR_rotated_vs_Cycles_rotated']=component_errors(p[:,2],r['Cycles_rotated'])
        light=m.numeric(root/a/'Final-Ambient-Joint/step-10000/illumination.npz')
        truth=audit.lookup_numpy(hdr,light['directions'])
        estimate=light['linear_RGB']
        weights=np.sqrt(np.sin((np.arange(truth.shape[0])+.5)*np.pi/truth.shape[0]))[:,None,None]
        x,y=estimate*weights,truth*weights
        gain=float(np.sum(x*y)/np.sum(x*x))
        own_rows={k:np.concatenate([v[k] for v in own[a]]) for k in own[a][0]}
        own_rgb=dict(estimated_vs_Cycles=score(own_rows['pred'][:,0,2],own_rows['original'][:,2]),
            HDR_original_vs_Cycles=score(own_rows['pred'][:,1,2],own_rows['original'][:,2]),
            HDR_rotated_vs_Cycles=score(own_rows['pred'][:,2,2],own_rows['rotated'][:,2]))
        results[a]=dict(physical=numeric,Beckmann_HDR_only=model,residual_interactions=residual,
             own_support_RGB=own_rgb,per_camera=per_camera[a],
             Cycles_full_scene_discrepancy=cross_family,light=dict(raw=score(x,y),aligned=score(gain*x,y),gain=gain),
             endpoint=10000,training_seconds=reports[a]['training']['elapsed_seconds'])
    m.write(root/'summary.json',dict(arms=results,coverage=coverage,cycles_components_admitted=components_ok,
            physical_interpretation='authored GGX parameter-equivalent Beckmann diagnostics; no claim of cross-BRDF physical equivalence'))
