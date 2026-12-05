"""File-only endpoint verification and whole-recipe comparison."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks import bell_nero_gate29 as g
from benchmarks.bell_geometry_e11 import mesh_arrays
from benchmarks.bell_geometry_gate103_replay_v3 import compare_surface
from experiments import bell_geometry_gate10_v1 as gate10
from experiments import bell_geometry_gate11_evaluate as inherited
from experiments import bell_geometry_gate11_verify as replay
from experiments import evaluate_bell_geometry_gate25 as controls
from experiments import evaluate_bell_tensor_appearance_gate24 as prior
from experiments import report_bell_geometry_gate25 as report
from experiments.bell_nero_gate29_evaluate import official_summary
from infrastructure.signatures import require
from scientific_variants.geometry_tensor_ide_v1 import bind_method as bind


def verify_fields(folder,row,outside):
    raw=np.load(folder/'raw-SDF-grid.npy',allow_pickle=False,mmap_mode='r')
    sentinel=np.load(folder/'official-sentinel-field.npy',allow_pickle=False,mmap_mode='r')
    require(raw.shape==sentinel.shape==outside.shape==(512,512,512) and raw.dtype==sentinel.dtype==np.float32
            and row['official']['grid_calls']==row['official']['MC_calls']==1 and row['grid_tiles']==512,
            'Detached official field capture')
    for start in range(0,512,32):
        s=slice(start,start+32)
        require(np.isfinite(raw[s]).all() and np.array_equal(sentinel[s],np.where(outside[s],np.float32(1),raw[s])),
                'Official sphere sentinel replay differs')
    require(inherited.p.negative_extension(raw,outside)==row['negative_extension'],
            'Raw field domain extension replay differs')
    official=row['official']
    mesh=g.check(folder/'official-nero-300000.ply',official['mesh'])
    with np.load(folder/'official-returned.npz',allow_pickle=False) as p:
        require(official_summary(p['vertices'],p['faces'])==official['returned_summary'],
                'Official returned mesh summary differs')
    with np.load(folder/'official-processed.npz',allow_pickle=False) as p:
        require(official_summary(p['vertices'],p['faces'])==official['summary'],'Published extraction summary differs')
        if len(p['faces']):
            v,faces=mesh_arrays(mesh)
            require(np.array_equal(v,p['vertices'].astype(np.float32)) and np.array_equal(faces,p['faces']),
                    'Official PLY readback differs')
        else:
            with mesh.open('rb') as stream:
                first=stream.read(4096).split(b'end_header',1)[0]
                require(b'element face 0' in first or len(p['vertices'])==0,'Empty official mesh differs')


def verify_domain(folder,row,f,outside):
    policy=inherited.p.policy
    valid,partial=policy.domain_cells(outside)
    if row.get('no_supported_surface'):
        controls.verify_empty(row,folder,valid,partial)
        return []
    voxel=np.load(folder/'raw-voxel-vertices.npy',allow_pickle=False)
    faces=np.load(folder/'raw-faces.npy',allow_pickle=False)
    world=np.load(folder/'raw-world-vertices.npy',allow_pickle=False)
    require(np.array_equal(world,voxel/511*2-1),'Common mesh coordinate replay differs')
    keep,reason,possible,supported=policy.face_domain(voxel,faces,valid,partial)
    with np.load(folder/'face-domain.npz',allow_pickle=False) as z:
        require(all(np.array_equal(z[k],v) for k,v in dict(retained=keep,reason=reason,
            possible_cells=possible,supported_cells=supported).items()),'Common domain replay differs')
    cv,cf,mapping,retained,removed,cleanup=policy.numerical_cleanup(world,faces,keep)
    v,t=mesh_arrays(g.check(folder/'candidate.ply',row['mesh']))
    require(np.array_equal(cv,v) and np.array_equal(cf,t) and cleanup==row['cleanup'],'Common mesh cleanup replay differs')
    with np.load(folder/'cleanup-mappings.npz',allow_pickle=False) as z:
        require(all(np.array_equal(z[k],v) for k,v in dict(raw_vertex_to_candidate=mapping,
            candidate_face_to_raw=retained,removed_exact_zero_raw_faces=removed).items()),'Cleanup mapping replay differs')
    summary,labels,edges=policy.topology(v,t)
    with np.load(folder/'topology-after-cleanup.npz',allow_pickle=False) as z:
        require(summary==row['topology_after'] and np.array_equal(z['face_labels'],labels)
                and np.array_equal(z['boundary_edges'],edges),'Common topology replay differs')
    rounds=[]
    require([x['camera'] for x in row['views']]==list(inherited.prior.original.EVAL_IDS) and
            [x['camera'] for x in row['fitting']]==f['splits']['train'],'Incomplete split raster audit')
    replay.verify_six(folder,row['views'],g.STEP,rounds)
    with patch.object(inherited.audit,'sdf_consistency',controls.consistency_probe()):
        gate10.verify_sdf(folder/'sdf-witnesses.npz',row['SDF_gate'])
    for data in row['fitting']:
        c=data['camera']
        with np.load(folder/'fitting'/f'{c}.npz',allow_pickle=False) as z, \
                np.load(Path(f['oracle_root'])/'rays'/f'{c}.npz',allow_pickle=False) as ref:
            oracle=dict(hit=ref['hit'],normal=ref['normals'],position=ref['positions'],depth=ref['depth'])
            reconstructed={k:z[k] for k in ('hit','normal','position','depth')}
            observed,masks=inherited.p.original.paired_surface(oracle,reconstructed,ref['directions'])
            rounds.extend(dict(camera=c,scope='fit',**x) for x in compare_surface(
                {k:data[k] for k in observed},observed))
            require(all(np.array_equal(z[k],v) for k,v in masks.items()),'Fitting support replay differs')
    return rounds


def supported_archive(f,root,evaluation,check_render):
    row=evaluation['steps'][-1]
    require(row['step']==g.STEP and evaluation['status']=='complete','Partial archive geometry')
    for camera in f['splits']['train']+f['splits']['validation']+f['splits']['held_view_nvs']:
        folder='fitting' if camera in f['splits']['train'] else 'rasters'
        name=f'{g.STEP}/{folder}/{camera}.npz'
        if row.get('no_supported_surface'):
            require(not (root/name).exists(),'Unexpected raster for absent endpoint')
        else:
            g.check(root/name,evaluation['artifacts'][name])
    for camera in f['incident_pixel_ids']:
        if evaluation['incident_visibility'][camera]['points']:
            name=f'{g.STEP}/incident-{camera}.npz'
            g.check(root/name,evaluation['artifacts'][name])
    if check_render:
        for camera in f['splits']['held_view_nvs']:
            if evaluation['fixed_material']['views'][camera]['points']:
                name=f'{g.STEP}/fixed-material/{camera}.npz'
                g.check(root/name,evaluation['artifacts'][name])


def compare(f,directories,receipts):
    """Reuse the published pooled/paired support statistics without factorial claims."""
    def supports(cells,key):
        groups=[(cell,) for cell in cells]+list(combinations(cells,2))
        return {name:(group,np.logical_and.reduce([cells[c][key] for c in group]))
                for name,group in [*(('+'.join(x),x) for x in groups),('all_methods',tuple(cells))]}
    pair=bind(report.comparison,[
        ("cameras[c]=dict(full_support=counts,scores=by_camera,\n                        factorial=errors_for_factorial(by_camera['all_four'],counts))",
         'cameras[c]=dict(full_support=counts,scores=by_camera)'),
        ("v['scores']['all_four']['Gate22']", "v['scores']['all_methods']['Gate22']"),
        ("all_four_render_interpretation='comparative' if admissible else 'limited_overlap_descriptive_only',\n"
         "                factorial=errors_for_factorial(total['all_four'],full)",
         "all_methods_render_interpretation='comparative' if admissible else 'limited_overlap_descriptive_only'")],
        supports=supports)
    result=pair(f,directories)
    result['comparison_scopes']=dict(primary='NeRO vs Gate22 complete recipe',
        rgb_only='NeRO vs 25-A without explicit silhouette supervision, different appearance and losses',
        supplementary='Gate24 and 25-B use degree-two appearance')
    with patch.object(report.b,'CELLS',tuple(directories)):
        result['incidence']=report.incident(f,directories,receipts)
    return result


def raster_metrics(f,root,receipts):
    """Keep per-camera fitting, validation and held counts and pooled IoU/recall."""
    import csv
    names=('oracle','common','oracle_only','reconstruction_only','matched_support','excluded_common',
           'facing_failures','distance_failures','normal_failures','common_grazing')
    domain=('oracle_domain_unsupported','missing_inside_domain','missing_outside_domain')
    total={}
    with (root/'per-camera.csv').open('x',newline='') as file:
        fields=['arm','camera','split','IoU',*names,*domain,'normal_p95','depth_p95','displacement_p95']
        writer=csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        for cell,r in receipts.items():
            row=r['steps'][-1]
            rows=report.absence_rows(f) if row.get('no_supported_surface') else row['fitting']+row['views']
            require(len(rows)==128,'Incomplete full-raster archive')
            sums=defaultdict(lambda:defaultdict(int))
            for x in rows:
                role=x['split']
                counts={k:x[k] for k in names}
                for k,n in counts.items():
                    sums[role][k]+=n
                writer.writerow(dict(arm=cell,camera=x['camera'],split=role,IoU=x['silhouette_iou'],**counts,
                    **{k:x.get(k) for k in domain},
                    normal_p95=(x['signed_normal_error_degrees'] or {}).get('p95'),
                    depth_p95=(x['absolute_depth_error'] or {}).get('p95'),
                    displacement_p95=(x['surface_displacement'] or {}).get('p95')))
            total[cell]={role:dict(counts,iou=counts['common']/(counts['oracle']+counts['reconstruction_only']),
                recall=counts['common']/counts['oracle'],
                precision=counts['common']/(counts['common']+counts['reconstruction_only'])
                    if counts['common']+counts['reconstruction_only'] else None)
                for role,counts in sums.items()}
    return total


def verify(f,args,root):
    for phase in ('train','evaluate'):
        require((root/f'{phase}-exit-code.txt').read_text().strip()=='0'
                and (root/f'{phase}-container-absent.txt').read_text().strip()=='absent',
                'Missing durable native process completion')
    require((root/'image-id.txt').read_text().strip()==f['image'] and
            int((root/'tmux-server.pid').read_text())>1,'Detached launcher evidence')
    trained=g.completed_training(f,args,root/'train')
    where=root/'evaluate'
    record=g.read(where/'evaluation.json')
    require(all(record.get(k)==v for k,v in g.context(f,args,'evaluate').items())
            and record['training_receipt']==g.item(root/'train/training.json')
            and record['status']=='complete' and record['cleanup_verified']
            and record['backend']==f['evaluation_backend'] and not record['geometry_admitted']
            and record['neural_render_calls']==record['optimizer_updates']==record['material_recovery_updates']==0
            and record['checkpoint_loads']==1 and len(record['steps'])==1,'Detached official evaluation')
    for name,identity in record['artifacts'].items():
        g.check(where/name,identity)
    row=record['steps'][0]
    require(row['checkpoint']==trained['endpoint_checkpoint'] and row['network_preserved']
            and row['network_sha256']==trained['endpoint_network_sha256'] and row['MC_attempts']==row['MC_returns']==1,
            'Unverified evaluated endpoint or marching-cubes work')
    folder=where/str(g.STEP)
    outside=np.load(g.check(Path(f['outside_mask_path']),f['outside_mask']),allow_pickle=False,mmap_mode='r')
    verify_fields(folder,row,outside)
    rounds=verify_domain(folder,row,f,outside)
    supported_archive(f,where,record,True)
    if not row.get('no_supported_surface'):
        angular=prior.fixed_comparison(f,root,Path(f['gate22_root']),record)
        prior.matched_incidence(f,root,Path(f['gate22_root']),record)
    else:
        require(record['incident_visibility']==controls.no_incidence(f) and
                record['fixed_material']['counters']=={k:0 for k in f['fixed_material_work']['counters']} and
                all(v['points']==0 for v in record['fixed_material']['views'].values()),'Absent mesh did evaluation work')
        angular=None
    directories={'NeRO':root}
    receipts={'NeRO':record}
    for cell,archive in f['comparators'].items():
        path=Path(archive['root'])
        r=g.read(g.check(path/'evaluate/evaluation.json',archive['receipt']))
        g.check(path/archive['verification_path'],archive['verification'])
        supported_archive(f,path/'evaluate',r,cell!='Gate22')
        directories[cell]=path
        receipts[cell]=r
    by_pair=compare(f,directories,receipts)
    dest=root/'analysis'
    dest.mkdir()
    raster=raster_metrics(f,dest,receipts)
    g.write(dest/'comparison.json',dict(by_pair,raster_by_split=raster,official_extraction=row['official'],
        original_domain_extension=row['negative_extension'],replayed_fixed_material=angular,
        endpoint=g.STEP,train_seconds=trained['wall_seconds'],evaluate_seconds=record['wall_seconds']))
    g.write(dest/'verification.json',dict(status='verified_official_nero_endpoint',publication_endpoint=g.STEP,
        training=g.item(root/'train/training.json'),evaluation=g.item(where/'evaluation.json'),
        comparison=g.item(dest/'comparison.json'),raster_metrics=g.item(dest/'per-camera.csv'),
        archived_receipts={key:v['receipt'] for key,v in f['comparators'].items()},
        roundoff_events=rounds,eligible_geometry=record['geometry_quality_eligible'],geometry_admitted=False,
        historical_checkpoint_loads=0,additional_rendering=0))
