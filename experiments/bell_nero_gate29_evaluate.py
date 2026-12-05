"""Single official NeRO endpoint with original and common-policy extractions."""
import os
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks import bell_nero_gate29 as g
from experiments import bell_geometry_gate11_evaluate as inherited
from experiments import bell_geometry_gate25 as baseline
from experiments import bell_practical_gate22 as practical
from experiments import evaluate_bell_geometry_gate25 as controls
from experiments import evaluate_bell_tensor_appearance_gate24 as materials
from experiments.bell_geometry_gate10_train_v1 import own_checkpoint,state_sha
from experiments.bell_geometry_gate101 import Queries,save_array
from experiments.donut_reconstructed_geometry_v1 import save
from infrastructure.g_checkpoint import strict_network_load
from scientific_variants.geometry_tensor_ide_v1 import bind_method as bind
from infrastructure.signatures import require


def official_summary(vertices,faces):
    v=np.asarray(vertices).astype(np.float32).reshape(-1,3)
    t=np.asarray(faces,dtype=np.int64).reshape(-1,3)
    require(np.isfinite(v).all() and len(t)<=4000000 and (t>=0).all() and (t<len(v)).all(),
            'Invalid official TriMesh payload')
    xyz=v[t].astype(float)
    area=np.linalg.norm(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]),axis=1)/2
    near=(abs(np.linalg.norm(xyz,axis=2)-1)<=2/511).all(1)
    nondegenerate=t[area>0]
    topology=(inherited.p.policy.topology(v,nondegenerate)[0] if len(nondegenerate) else
              dict(edge_connected_components=0,open_boundary_edges=0,nonmanifold_edges=0))
    return dict(vertices=len(v),faces=len(t),zero_area_faces=int((area==0).sum()),
                total_area=float(area.sum()),near_unit_sphere_area=float(area[near].sum()),
                nondegenerate_subset_topology=topology)


def capture(network, field, folder, outside, torch, row, budget, progress):
    """Reuse official extraction, with its original fields captured in one pass."""
    import trimesh
    require(version('trimesh')=='4.12.2','Official export runtime differs')
    dense=bind(inherited.dense_field,[('    del masked',
        "    save_array(out/'official-sentinel-field.npy',masked)\n    del masked")],save_array=save_array)
    # Count grid queries before the original CUDA evaluation and independently
    # retain the pre-sentinel grid in the inherited capture.
    raw=dense(network,folder,outside,torch,row,budget,progress)
    require(row['grid_tiles']==512,'Incomplete endpoint grid')
    masked=np.load(folder/'official-sentinel-field.npy',allow_pickle=False)
    attempts=[]
    def existing_grid(*args,**kwargs):
        require(not attempts,'Official extractor requested another grid')
        attempts.append(1)
        return masked
    def forbidden_query(*args,**kwargs):
        raise ValueError('Second SDF grid query is forbidden')
    with patch.object(field,'extract_fields',existing_grid),torch.no_grad():
        box=torch.ones(3)
        v,f=field.extract_geometry(-box,box,512,0,forbidden_query)
    require(len(attempts)==1 and np.isfinite(v).all() and len(f)<=4000000,'Official extraction did not complete')
    save(folder/'official-returned.npz',dict(vertices=v,faces=f))
    mesh=trimesh.Trimesh(v,f)
    path=folder/'official-nero-300000.ply'
    mesh.export(str(path))
    save(folder/'official-processed.npz',dict(vertices=np.asarray(mesh.vertices),faces=np.asarray(mesh.faces)))
    row['official']=dict(mesh=g.item(path),grid_calls=1,MC_calls=1,
                         returned_summary=official_summary(v,f),summary=official_summary(mesh.vertices,mesh.faces),
                         scope='published extractor, mesh/topology diagnostic only')
    return raw


def run(f,args,out,r,torch,budget,progress):
    import yaml
    from network import field,renderer
    train_root=Path('/inputs/training-result')
    trained=g.completed_training(f,args,train_root)
    r['training_receipt']=g.item(train_root/'training.json')
    require(r['backend']==f['evaluation_backend'],'Corrected evaluator BVH differs')
    for name,identity in f['eval_files'].items():
        g.check(Path('/inputs/oracle')/name,identity)
    outside=np.load(g.check(Path('/inputs/mask.npy'),f['outside_mask']),allow_pickle=False,mmap_mode='r')
    valid,any_inside=inherited.p.policy.domain_cells(outside)
    require(inherited.p.policy.cell_counts(valid,any_inside)==f['domain']['cell_counts'],'Shared endpoint domain differs')
    workspace=out/'workspace'
    workspace.mkdir()
    (workspace/'assets').symlink_to(g.CODE_MOUNT/'assets',target_is_directory=True)
    os.chdir(workspace)
    cfg=yaml.safe_load((g.CODE_MOUNT/g.CONFIG).read_text())
    network=renderer.NeROShapeRenderer(cfg,training=False)
    path=g.check(train_root/trained['endpoint_relative'],trained['endpoint_checkpoint'])
    r['checkpoint_window']=str(path)
    try:
        identity,owned=own_checkpoint(path,g.STEP,network,torch,expected=trained['endpoint_checkpoint'])
    finally:
        del r['checkpoint_window']
    load_report=strict_network_load(network,owned['network_state_dict'],torch)
    del owned
    network.eval().cuda()
    before=state_sha(network.state_dict())
    require(before==trained['endpoint_network_sha256'],'Official endpoint network differs')
    folder=out/str(g.STEP)
    folder.mkdir()
    row=dict(step=g.STEP,checkpoint=identity,network_sha256=before,strict_load=load_report,
             grid_tiles=0,MC_calls=0,MC_attempts=0,MC_returns=0,primary_BVH_rays=0,CPU_ray_checks=0,views=[])
    r.update(steps=[row],optimizer_updates=0,neural_render_calls=0,material_recovery_updates=0)
    with patch.object(torch.optim.Adam,'step',side_effect=AssertionError('Optimizer update in endpoint evaluator')):
        raw=capture(network,field,folder,outside,torch,row,budget,progress)
        # Gate 25 uses the same supported-cell candidate and explicitly preserves
        # empty surfaces rather than replacing them or hiding failed support.
        candidate=controls.capture_runner().__globals__['candidate']
        v,t=candidate(raw,valid,any_inside,folder,row)
        row['negative_extension']=inherited.p.negative_extension(raw,outside)
        if v is None:
            row.update(fitting=[],fitting_BVH_rays=0,fitting_CPU_checks=0,neural_rays=0)
            r['incident_visibility']=controls.no_incidence(f)
            r['fixed_material']=dict(counters={k:0 for k in f['fixed_material_work']['counters']},
                                     views={c:dict(points=0,refined=[],convergence=None)
                                            for c in f['splits']['held_view_nvs']})
        else:
            points,normals=inherited.prior.geometry_audit(v,t,valid,any_inside,f,folder,row,torch,budget,progress)
            witness=bind(inherited.audit.surface_witnesses,[
                ("8<len(triangles)<=g.LIMITS['max_mesh_faces']", "0<len(triangles)<=g.LIMITS['max_mesh_faces']")])
            centers,n,fi,vi=witness(v,t)
            x=np.concatenate((centers[fi],v[vi],points)).astype(np.float32)
            nn=np.concatenate((-n[fi],np.zeros((len(vi),3)),normals))
            query=Queries(network.sdf_network.sdf,torch,f['work']['raw_SDF_point_witnesses'],
                          f['work']['raw_SDF_gradient_witnesses'],row.setdefault('SDF_work',{}))
            gate,arrays=controls.consistency_probe()(x,nn,query)
            save(folder/'sdf-witnesses.npz',dict(**arrays,selected_faces=fi,selected_vertices=vi))
            row['SDF_gate']=gate
            fitting=bind(inherited.fitting_views,[("row['fitting_CPU_checks']==64", "row['fitting_CPU_checks']==0")])
            fitting(dict(f,fitting_ids=f['splits']['train'],neural_panel={}),v,t,valid,any_inside,
                    network,torch,None,folder,row,budget,progress)
            require(row['fitting_BVH_rays']==f['work']['fitting_BVH_rays'] and
                    row['primary_BVH_rays']==f['work']['audit_BVH_rays'] and
                    row['CPU_ray_checks']==f['work']['audit_CPU_rays'] and row['neural_rays']==0,
                    'Unexpected endpoint ray inventory')
            directional=bind(practical.visibility,[
                ("valid=np.flatnonzero(a['valid'])",
                 "valid=np.intersect1d(np.flatnonzero(a['valid']), f['incident_pixel_ids'][c])"),
                ("ids=valid[np.linspace(0,len(valid)-1,min(64,len(valid)),dtype=int)]", "ids=valid")])
            with torch.no_grad():
                r['incident_visibility']=directional(f,out,torch)
            require(sum(2*v['direction_pairs'] for v in r['incident_visibility'].values())<=f['incident_ray_cap'],
                    'Incident visibility directions exceeded authorization')
            materials.render_true(f,out,r,torch,budget,progress)
    row['network_preserved']=state_sha(network.state_dict())==before and all(p.grad is None for p in network.parameters())
    require(row['network_preserved'] and row['MC_attempts']==row['MC_returns']==1,'Endpoint state/work changed')
    r['geometry_quality_eligible']=row['SDF_gate']['passed'] and all(x['passed'] for x in row['views'])
    r['geometry_admitted']=False
    progress()
