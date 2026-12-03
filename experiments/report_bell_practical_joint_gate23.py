"""Saved-array publication pooling; no model construction or rendering."""
from pathlib import Path
import csv
import json
import numpy as np
from benchmarks import bell_practical_joint_gate23 as m
from experiments import analyze_bell_practical_joint_gate23 as a
from experiments.analyze_bell_tensor_gate16 import FLOOR
from experiments.bell_tensor_gate16_v2 import reference_map


def report():
    f=m.frozen(m.ROOT/m.FREEZE,'244dfafbae1c612007a76445c2eecfe14487679af561bbe16a032ffb9de62833')
    p=m.paths(f);batch=Path(f['host_output']);out=batch/'publication';out.mkdir()
    names=('Gate23','Gate19','Gate20');physical={name:[] for name in names};eligible=[]
    render={};geometry_rows=[];coverage=[];scalar_bias=[];uncertainty=[];native_scores=[]
    old={}
    for gate in (19,20):
        proof=m.read(m.ROOT/f'docs/results/publication_gate{gate}/complete-v{1 if gate==19 else 2}/publication-manifest.json')
        root=Path(proof['external_batch_path'])/'held'
        phase=proof['phases']['held']
        identity=phase['identity'] if isinstance(phase['receipt'],str) else phase['receipt']
        receipt=m.read(m.check(root/'receipt.json',identity))
        old[f'Gate{gate}']=(root,receipt)
    cohorts={}
    native=m.read(batch/m.ARM/'recovery.json')
    for c in f['splits']['held_view_nvs']:
        view=m.view(f,p,int(c));ids=view['pixel_indices'];current=m.numeric(batch/'analysis'/f'physical-10000-{c}.npz')
        previous={gate:a.archived_physical(f,p,gate,c) for gate in names[1:]}
        common=current['pixel_indices']
        for index,_ in previous.values():common=np.intersect1d(common,index)
        values={'Gate23':{k:v[np.searchsorted(current['pixel_indices'],common)] for k,v in current.items() if k!='pixel_indices'}}
        for gate,(index,v) in previous.items():values[gate]={k:x[np.searchsorted(index,common)] for k,x in v.items()}
        eligible.append(np.logical_and.reduce([values[name]['source_orientation_eligible'] for name in names]))
        for name in names:physical[name].append(values[name])
        z=m.numeric(batch/'held'/f'camera-{c}.npz');ix=np.searchsorted(ids,common)
        audit=m.numeric(m.check(p['audit']/f'rasters/{c}.npz',f['audit_files'][f'rasters/{c}.npz']))
        refids=a.full_truth(f,p,batch,c,'L1')['pixels']
        coverage.append(dict(camera=c,raster=128**2,reconstructed_hits=len(ids),oracle_foreground=len(refids),
            common_hit=len(np.intersect1d(ids,refids)),valid_source=len(current['pixel_indices']),
            undefined_physical=len(ids)-len(current['pixel_indices']),missing=len(np.setdiff1d(refids,ids)),
            excess=len(np.setdiff1d(ids,refids)),shared_background=128**2-len(np.union1d(refids,ids)),
            comparison_common=len(common)))
        full_targets={}
        for light in ('L1','third'):
            target=a.full_truth(f,p,batch,c,light);full=np.zeros((2,128**2,3,3))
            full[:,target['pixels']]=target['components'][:,:,0];full_targets[light]=full
            g19root,g19receipt=old['Gate19'];name=f'{light}-camera-{c}.npz'
            g19=m.numeric(m.check(g19root/name,g19receipt['outputs'][name]));role=1 if light=='L1' else 2
            g20root,g20receipt=old['Gate20'];name=f'camera-{c}.npz'
            g20=m.numeric(m.check(g20root/name,g20receipt['outputs'][name]))
            captures={'Gate19':g19['components'][1,np.searchsorted(g19['pixels'],common),role],
                'Gate20':g20['components'][1,np.searchsorted(g20['pixels'],common),1 if light=='L1' else 2],
                'Gate23':z['components'][1,ix,1 if light=='L1' else 2]}
            if light=='L1':
                captures['Gate20-estimated']=g20['components'][1,np.searchsorted(g20['pixels'],common),0]
                captures['Gate23-estimated']=z['components'][1,ix,0]
            for method,value in captures.items():
                for k,component in enumerate(('diffuse','specular','RGB')):
                    render.setdefault((method,light,component),[]).append(a.residual_sums(value[:,k],full[1,common,k]))
        target=full_targets['L1'][1,ids]
        complete_draw=m.numeric(batch/m.ARM/f'native-draws/step-10000-camera-{c}.npz')['draws'][:,:,[1,2,0]]
        predicted=complete_draw.mean(0)
        for k,component in enumerate(('diffuse','specular','RGB')):
            native_scores.append(dict(camera=c,component=component,**a.residual_sums(predicted[:,k],target[:,k])))
        fields=m.numeric(batch/m.ARM/f'step-10000/camera-{c}/materials.npz')
        _,valid,truth=a.truth(f,p,int(c),view)
        scalar_bias.append(dict(color=fields['kd'][fields['hit_mask']][valid]-truth['oracle_color'],
                                metal=(fields['metallic'][fields['hit_mask']][valid]-truth['oracle_metallic']).reshape(-1)))
        common_hit=audit['common'][ids];angle=np.full(len(ids),np.nan);distance=np.full(len(ids),np.nan)
        angle[common_hit]=np.degrees(np.arccos(np.clip((audit['reconstructed_normal'][ids[common_hit]]*
                                      audit['oracle_normal'][ids[common_hit]]).sum(1),-1,1)))
        distance[common_hit]=np.linalg.norm(audit['reconstructed_position'][ids[common_hit]].astype(float)-
                                           audit['oracle_position'][ids[common_hit]],axis=1)
        groups=dict(valid_source=valid,invalid_common=common_hit&~valid,excess=~audit['oracle_hit'][ids],
            grazing=common_hit&(np.minimum((view['normals']*view['outgoing']).sum(1),
                                  (audit['oracle_normal'][ids]*view['outgoing']).sum(1))<.1))
        for low,high in ((0,5),(5,15),(15,30),(30,181)):groups[f'normal_{low}_{high}']=common_hit&(angle>=low)&(angle<high)
        for low,high in ((0,.002),(.002,.005),(.005,.02),(.02,10)):
            groups[f'displacement_{low}_{high}']=common_hit&(distance>=low)&(distance<high)
        gap=m.original.g13.old.gap(truth['oracle_widths']);near=np.zeros(len(ids),bool);near[valid]=gap<.1
        groups['near_isotropic_source']=near
        inc=m.numeric(m.check(p['audit']/f'incident-{c}.npz',f['audit_files'][f'incident-{c}.npz']))
        index=np.searchsorted(ids,inc['ids'])
        for name,select in [('incident_horizon_difference',(inc['facing'][0]^inc['facing'][1]).any(1)),
                ('incident_visibility_difference',((inc['visible'][0]^inc['visible'][1])&inc['facing'].all(0)).any(1)),
                ('incident_panel',np.ones(len(index),bool))]:
            mask=np.zeros(len(ids),bool);mask[index[select]]=True;groups[name]=mask
        for name,mask in groups.items():
            pick=np.isin(current['pixel_indices'],ids[mask]);row=cohorts.setdefault(name,dict(physical=[],render=[],normal=[],distance=[]))
            row['physical'].append({k:v[pick] for k,v in current.items() if k!='pixel_indices'})
            row['render'].append(a.residual_sums(z['components'][1,mask,0,2],target[mask,2]))
            row['normal'].append(angle[mask&common_hit]);row['distance'].append(distance[mask&common_hit])
        # Saved quadrature uncertainty on exactly the primary common support.
        for role in range(5):
            pick=valid if role>=3 else np.ones(len(ids),bool)
            for k,component in enumerate(('diffuse','specular','RGB')):
                delta=z['components'][1,pick,role,k]-z['components'][0,pick,role,k]
                uncertainty.append(dict(camera=c,role=m.ROLES[role],component=component,
                    **a.residual_sums(delta,np.zeros_like(delta))))
    match=np.concatenate(eligible);physical_result={}
    for method,parts in physical.items():
        joined={k:np.concatenate([v[k] for v in parts]) for k in parts[0]}
        result={key:a.distribution(joined[key]) for key in ('Q_source','Q_receiving','source_major_error','source_minor_error',
            'source_major_bias','source_minor_bias','source_color_error','source_metallic_error','gap')}
        result.update(common_orientation=a.distribution(joined['orientation_source'][match]),common_orientation_count=int(match.sum()))
        physical_result[method]=result
    m.write(out/'matched-comparison.json',dict(camera_ids=f['splits']['held_view_nvs'],common_physical_count=sum(x['comparison_common'] for x in coverage),
        common_orientation_count=int(match.sum()),physical=physical_result,
        rendering=[dict(method=method,light=light,component=component,**a.pool_scores(parts)) for (method,light,component),parts in render.items()],
        distinction='Whole recipe/pipeline comparison; geometry, training acquisition and fitting support differ'))
    pooled_cohorts={}
    for name,row in cohorts.items():
        q=np.concatenate([v['Q_source'] for v in row['physical']]);near_gap=np.concatenate([v['gap'] for v in row['physical']])
        pooled_cohorts[name]=dict(RGB=a.pool_scores(row['render']),Q_source=a.distribution(q),predicted_gap=a.distribution(near_gap),
            normal_degrees=a.distribution(np.concatenate(row['normal'])),displacement=a.distribution(np.concatenate(row['distance'])))
    m.write(out/'pooled-geometry-cohorts.json',pooled_cohorts)
    m.write(out/'coverage.json',dict(cameras=coverage,pooled={k:sum(x[k] for x in coverage) for k in coverage[0] if k!='camera'},
        fitting_observations=491272,fitting_physical=488850,validation_observations=4155,validation_physical=4139))
    m.write(out/'native-and-quadrature-uncertainty.json',dict(native_component_vs_L1_positive_geometry=native_scores,independent_grid_changes=uncertainty))
    m.write(out/'signed-scalar-bias.json',dict(source_color=np.concatenate([x['color'] for x in scalar_bias]).mean(0).tolist(),
        source_metallic=float(np.concatenate([x['metal'] for x in scalar_bias]).mean())))
    # Preserve the frozen CSV; correct only a separate derived reporting artifact.
    history=[json.loads(line) for line in (batch/m.ARM/'training.jsonl').read_text().splitlines()]
    with (out/'floor-corrected-training-trajectory.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['step','native_RGB_loss','native_zero_residual_floor','excess_above_floor'],lineterminator='\n')
        writer.writeheader();writer.writerows(dict(step=row['completed_updates'],native_RGB_loss=row['RGB_loss'],
            native_zero_residual_floor=float(FLOOR),excess_above_floor=float(row['RGB_loss']-FLOOR)) for row in history)
    windows=[dict(start=i+1,end=i+500,mean_excess=float(np.mean([r['RGB_loss'] for r in history[i:i+500]])-FLOOR)) for i in range(0,10000,500)]
    gradients=[r for r in history if 'gradient_interactions' in r]
    m.write(out/'reporting-correction-and-diagnostics.json',dict(actual_loss='sqrt(sum((prediction-target)^2, channels)+.001)',
        native_floor=float(FLOOR),preserved_incorrect_CSV=m.item(batch/'analysis/training-trajectory.csv'),
        correction='Original frozen reporting subtracts .001; the native zero-residual floor is sqrt(.001). No scientific computation changed.',
        native_source=m.item(m.ROOT/'scientific_sources/material_a/network/renderer.py'),windows=windows,
        white_light_gradient_ratio_final=float(gradients[-1]['gradient_interactions']['terms']['diffuse_white']['groups']['outer_light']/
            gradients[-1]['gradient_interactions']['terms']['photo']['groups']['outer_light'])))
    m.write(out/'manifest.json',dict(script=m.item(Path(__file__).resolve()),outputs={x.name:m.item(x) for x in out.iterdir() if x.is_file()},
        source_commit='689427d191d823468f317d8bd6d908f965a8d788',frozen_analysis=m.item(batch/'analysis/artifact-manifest.json'),
        held_offline_admission=m.item(batch/'held-offline-admission.json'),scientific_renders=0,checkpoint_loads=0))
    print(out)


if __name__=='__main__':report()
