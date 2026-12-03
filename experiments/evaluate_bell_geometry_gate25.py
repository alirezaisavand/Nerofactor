"""Reuse Gate 24 evaluation and make absent supported surfaces explicit."""
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks import bell_geometry_gate25 as b
from experiments import bell_geometry_gate11_evaluate as native
from experiments import bell_geometry_gate11_verify as replay
from experiments import bell_geometry_gate24 as tensor
from experiments import bell_practical_gate22 as practical
from experiments import evaluate_bell_tensor_appearance_gate24 as prior
from scientific_variants.geometry_tensor_ide_v1 import bind_method as bind


def checkpoint_without_surface(voxel, faces, keep, row):
    b.require(voxel.shape[1:]==faces.shape[1:]==(3,) and faces.dtype.kind in 'iu' and
              not np.any(keep), 'Malformed empty-surface extraction')
    row.update(no_supported_surface=True, geometry=dict(vertices=0,faces=0),
               topology_after=dict(edge_connected_components=0,open_boundary_edges=0,nonmanifold_edges=0),
               SDF_gate=dict(passed=False,eligible=0,reason='no supported surface'))
    return None,None


def capture_runner():
    candidate=bind(native.candidate, [
        ('8<len(faces)<=4000000 and np.isfinite(voxel).all() and\n'
         '            voxel.min()>=0 and voxel.max()<=511',
         'len(faces)<=4000000 and voxel.ndim==faces.ndim==2 and voxel.shape[1:]==faces.shape[1:]==(3,) and\n'
         '            np.isfinite(voxel).all() and (voxel>=0).all() and (voxel<=511).all() and\n'
         "            faces.dtype.kind in 'iu' and (faces>=0).all() and (faces<len(voxel)).all()"),
        ('    before,labels,edges=p.policy.topology(world,faces[keep])',
         '    if not keep.any():\n        return checkpoint_without_surface(voxel,faces,keep,row)\n'
         '    before,labels,edges=p.policy.topology(world,faces[keep])'),
    ], checkpoint_without_surface=checkpoint_without_surface)
    return bind(native.run, [
        ('            points,normals=prior.geometry_audit',
         '            if v is None:\n'
         "                row.update(fitting=[],fitting_BVH_rays=0,fitting_CPU_checks=0,neural_rays=0,\n"
         "                           negative_extension=p.negative_extension(raw,outside),network_preserved=state_sha(network.state_dict())==before)\n"
         "                require(row['network_preserved'],'Empty-surface evaluation changed network')\n"
         '                del network,raw;torch.cuda.empty_cache();budget();progress()\n'
         '                continue\n'
         '            points,normals=prior.geometry_audit'),
        ("r['observed']['renders']==128", "r['observed']['renders']==32*sum(not s.get('no_supported_surface',False) for s in r['steps'])"),
    ], candidate=candidate)


def no_incidence(f):
    return {c:dict(points=0,direction_pairs=0,above_both=0,horizon_disagreement=0,
                   visibility_disagreement_above_both=0) for c in f['incident_pixel_ids']}


def consistency_probe():
    # Small surfaces have measurable witnesses, but the unchanged eligibility threshold still fails.
    return bind(native.audit.sdf_consistency, [
        ("quality['minimum_sdf_interior_points']<=len(points)<=", "0<len(points)<=")])


def runner(tensor_aware):
    capture=capture_runner()
    visibility=bind(practical.visibility, [
        ("valid=np.flatnonzero(a['valid'])",
         "valid=np.intersect1d(np.flatnonzero(a['valid']), f['incident_pixel_ids'][c])"),
        ("ids=valid[np.linspace(0,len(valid)-1,min(64,len(valid)),dtype=int)]", "ids=valid")])
    surface_witness=bind(native.audit.surface_witnesses, [
        ("8<len(triangles)<=g.LIMITS['max_mesh_faces']", "0<len(triangles)<=g.LIMITS['max_mesh_faces']")])
    def evaluate(f, training, source, out, r, torch, budget, progress):
        appearance=tensor.selected_appearance() if tensor_aware else nullcontext()
        with appearance, patch.object(native.audit,'surface_witnesses',surface_witness), \
                patch.object(native.audit,'sdf_consistency',consistency_probe()):
            capture(f,training,source,out,r,torch,budget,progress)
        if r['steps'][-1].get('no_supported_surface'):
            r['incident_visibility']=no_incidence(f)
            r['fixed_material']=dict(counters={k:0 for k in f['fixed_material_work']['counters']},
                                     views={c:dict(points=0,refined=[],convergence=None)
                                            for c in f['splits']['held_view_nvs']})
            progress()
        else:
            with torch.no_grad():
                r['incident_visibility']=visibility(f,out,torch)
            prior.render_true(f,out,r,torch,budget,progress)
    return evaluate


def verify_empty(row, folder, valid, any_inside):
    voxel=np.load(folder/'raw-voxel-vertices.npy',allow_pickle=False)
    faces=np.load(folder/'raw-faces.npy',allow_pickle=False)
    world=np.load(folder/'raw-world-vertices.npy',allow_pickle=False)
    b.require(np.array_equal(world,voxel/511*2-1) and np.isfinite(voxel).all() and
              (voxel>=0).all() and (voxel<=511).all() and faces.dtype.kind in 'iu' and
              (faces>=0).all() and (faces<len(voxel)).all(),'Invalid empty-surface extraction witness')
    expected=native.p.policy.face_domain(voxel,faces,valid,any_inside)
    with np.load(folder/'face-domain.npz',allow_pickle=False) as z:
        b.require(all(np.array_equal(z[k],v) for k,v in zip(
            ('retained','reason','possible_cells','supported_cells'),expected)) and not expected[0].any(),
            'Empty supported surface does not replay')
    if not len(faces):
        grid=np.load(folder/'raw-SDF-grid.npy',allow_pickle=False,mmap_mode='r')
        b.require(float(grid.min())>=0 or float(grid.max())<0,'Empty marching cubes with level crossings')
    b.require(not row['views'] and not row['fitting'] and
              all(row[k]==0 for k in ('primary_BVH_rays','CPU_ray_checks','fitting_BVH_rays','fitting_CPU_checks','neural_rays')) and
              row['SDF_gate']==dict(passed=False,eligible=0,reason='no supported surface'),
              'Absent surface record includes mesh-dependent work')


def verify(f,args,out,training):
    r=b.read(out/'evaluate/evaluation.json')
    b.require(r['protocol']==b.PROTOCOL and r['variant']==f['variant'] and
              r['training_receipt']==b.item(out/'train/training.json'),'Evaluation is detached from training')
    dest=out/'analysis'
    dest.mkdir()
    n=sum(not row.get('no_supported_surface') for row in r['steps'])
    audit=bind(replay.verify, [
        ("r['observed']['renders']==128", "r['observed']['renders']==32*surfaces"),
        ("==p.LIMITS['audit_BVH_rays']", "==surfaces*196608"),
        ("==p.LIMITS['CPU_ray_checks']", "==surfaces*(384+64)"),
        ("==p.LIMITS['fitting_BVH_rays']", "==surfaces*122*128**2"),
        ("        voxel=np.load", "        if row.get('no_supported_surface'):\n"
         "            verify_empty(row,folder,valid,any_inside)\n            continue\n        voxel=np.load"),
        ("'complete_verified_O1_comparison'", "'complete_verified_gate25_geometry_audit'"),
    ], surfaces=n, verify_empty=verify_empty)
    with patch.object(native.audit,'sdf_consistency',consistency_probe()):
        audit(f,args,dest,training)
    if r['steps'][-1].get('no_supported_surface'):
        b.require(r['incident_visibility']==no_incidence(f) and
                  r['fixed_material']['counters']=={k:0 for k in f['fixed_material_work']['counters']} and
                  all(v==dict(points=0,refined=[],convergence=None) for v in r['fixed_material']['views'].values()),
                  'Undefined endpoint lists mesh-dependent work')
    else:
        visibility=prior.matched_incidence(f,out,Path(f['gate22_root']),r)
        rendering=prior.fixed_comparison(f,out,Path(f['gate22_root']),r)
        b.write(dest/'gate22-replay.json',dict(visibility=visibility,rendering=rendering))
