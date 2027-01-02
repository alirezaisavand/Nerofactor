"""One sparse proxy-normal integration solve. This module receives no reference data."""
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, cg

from benchmarks import bell_nero_gate29 as g, sphere_pair as pair
from benchmarks.bell_geometry_e11 import mesh_arrays
from benchmarks.bell_geometry_gate101 import write_ply
from experiments import smoothcylinder_normal_consensus as archive
from experiments.score_sphere_nero import cast
from infrastructure.signatures import require

POLICY = dict(min_vertex_views=2, full_vertex_views=4, max_view_spread_deg=15.,
              max_proxy_target_angle_deg=45., adaptive_angle_deg=20.,
              anchor_length=.08, anchor_base=.03, anchor_preserve=.30, displacement_smoothness=.08,
              min_edge_length=.001, max_displacement=.04, cg_rtol=1e-6, cg_iterations=800,
              min_area_ratio=.25, max_area_ratio=4., min_normal_dot=.50, trust_halvings=6)


def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-14)


def crosses(v, faces):
    a,b,c = v[faces].transpose(1,0,2)
    return np.cross(b-a,c-a)


def fitted_normals(v, faces, normals, db, inputs, work, o3d):
    seal = g.read(archive.file(inputs['seal']))
    cams = g.read(archive.file(inputs['calibration']))
    data = np.load(g.check(Path(inputs['targets']),seal['file']),mmap_mode='r',allow_pickle=False)
    pixels = archive.LATTICE.ravel()
    expected = (len(pair.FIT),pair.SIZE**2,4)
    require(seal['cameras']==list(archive.FITTING) and data.shape==expected and data.dtype==np.float32,
            'Unexpected fitting consensus layout')
    vector = np.zeros_like(v)
    weights = np.zeros(len(v))
    views = np.zeros(len(v),np.int32)
    rows = {}
    for i,camera in enumerate(archive.FITTING):
        fields = data[i,pixels]
        positive = fields[:,3]>0
        start, direction = pair.primary(*map(np.asarray,cams[camera]),pixels[positive])
        rays = np.column_stack((np.broadcast_to(start,direction.shape),direction)).astype(np.float32)
        ranges,_,ids = cast(db,rays,o3d,4)
        hit = np.isfinite(ranges)
        verts = faces[ids[hit]].ravel()
        target = np.repeat(fields[positive][hit],3,axis=0)
        coherent = np.einsum('ij,ij->i',normals[verts],target[:,:3]) >= np.cos(np.deg2rad(POLICY['max_proxy_target_angle_deg']))
        verts,target = verts[coherent],target[coherent]
        distinct,inverse = np.unique(verts,return_inverse=True)
        local = np.zeros((len(distinct),3))
        np.add.at(local,inverse,target[:,:3]*target[:,3,None])
        weight = np.zeros(len(distinct))
        np.maximum.at(weight,inverse,target[:,3])
        # Each fitting camera contributes at most one vote at a vertex.
        vector[distinct] += unit(local)*weight[:,None]
        weights[distinct] += weight
        views[distinct] += 1
        rows[camera] = dict(rays=len(rays), hits=int(hit.sum()), voting_vertices=len(distinct))
    require(sum(r['rays'] for r in rows.values())<=work['fitting_casts_max'],'Fitting ray ceiling')
    agreement = np.linalg.norm(vector,axis=1)/np.maximum(weights,1e-14)
    qualified = (views>=POLICY['min_vertex_views']) & (agreement>=np.cos(np.deg2rad(POLICY['max_view_spread_deg'])))
    confidence = np.where(qualified, weights/np.maximum(views,POLICY['full_vertex_views'])*agreement,0.)
    return unit(vector),confidence,views,rows


def assemble(v, faces, normals, target, confidence, policy):
    area = .5*np.linalg.norm(crosses(v,faces),axis=1)
    require(np.all(area>0),'Degenerate proxy faces')
    vertex_area = np.zeros(len(v))
    np.add.at(vertex_area,faces.ravel(),np.repeat(area/3.,3))
    require((vertex_area>0).all(),'Unused mesh vertices')
    disagreement = np.arccos(np.clip(np.einsum('ij,ij->i',normals,target),-1,1))
    drive = confidence*np.clip(disagreement/np.deg2rad(policy['adaptive_angle_deg']),0,1)
    anchor = (policy['anchor_base']+policy['anchor_preserve']*(1-drive))/policy['anchor_length']**2
    diag = vertex_area*anchor
    rhs = np.zeros(len(v))
    # Average targets carried by the incident vertices. Missing vertices contribute zero strength.
    face_target = unit(np.sum(target[faces]*confidence[faces,None],axis=1))
    strength = confidence[faces].mean(1)
    rows,cols,values = [],[],[]
    for a,b in ((0,1),(1,2),(2,0)):
        i,j = faces[:,a],faces[:,b]
        edge = v[j]-v[i]
        length = np.maximum(np.linalg.norm(edge,axis=1),policy['min_edge_length'])
        w = area/(3*length**2)
        d = w*strength
        ai = -np.einsum('ij,ij->i',face_target,normals[i])
        aj = np.einsum('ij,ij->i',face_target,normals[j])
        error = np.einsum('ij,ij->i',face_target,edge)
        smooth = w*policy['displacement_smoothness']
        np.add.at(diag,i,d*ai**2+smooth)
        np.add.at(diag,j,d*aj**2+smooth)
        np.add.at(rhs,i,-d*ai*error)
        np.add.at(rhs,j,-d*aj*error)
        off = d*ai*aj-smooth
        rows.extend((i,j));cols.extend((j,i));values.extend((off,off))
    ids = np.arange(len(v))
    rows.append(ids);cols.append(ids);values.append(diag)
    matrix = coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),
                        shape=(len(v),len(v))).tocsr()
    return matrix,rhs,drive


def integrate(v, faces, normals, target, confidence, policy):
    matrix,rhs,drive = assemble(v,faces,normals,target,confidence,policy)
    inv = 1/matrix.diagonal()
    pre = LinearOperator(matrix.shape,matvec=lambda x: inv*x)
    iterations = []
    u,info = cg(matrix,rhs,M=pre,rtol=policy['cg_rtol'],atol=0,maxiter=policy['cg_iterations'],
                callback=lambda _:iterations.append(None))
    require(info==0 and np.isfinite(u).all(),'Sparse integration did not converge')
    displacement = u[:,None]*normals
    scale = min(1.,policy['max_displacement']/max(np.max(np.abs(u)),1e-14))
    original = crosses(v,faces)
    original_area = np.linalg.norm(original,axis=1)
    for half in range(policy['trust_halvings']+1):
        q = (v+scale*displacement).astype(np.float32)
        updated = crosses(q.astype(np.float64),faces)
        ratio = np.linalg.norm(updated,axis=1)/original_area
        dot = np.einsum('ij,ij->i',unit(original),unit(updated))
        if (ratio>=policy['min_area_ratio']).all() and (ratio<=policy['max_area_ratio']).all() and (dot>=policy['min_normal_dot']).all():
            break
        scale *= .5
    else:
        raise ValueError('No valid displacement within frozen geometric trust region')
    return q,drive,dict(cg_iterations=len(iterations), relative_residual=float(np.linalg.norm(matrix@u-rhs)/max(np.linalg.norm(rhs),1e-14)),
                        scale=float(scale),halvings=half,min_face_area_ratio=float(ratio.min()),
                        max_face_area_ratio=float(ratio.max()),min_face_normal_dot=float(dot.min()))


def refine(inputs,work,out,identity):
    import open3d as o3d
    from benchmarks.bell_geometry_gate102 import topology

    start = time.monotonic()
    origin,faces = mesh_arrays(archive.file(inputs['proxy']))
    v = origin.astype(np.float64)
    require(len(v)<=work['vertices_max'] and len(faces)<=work['faces_max'],'Mesh exceeds work cap')
    geom = crosses(v,faces)
    require((np.linalg.norm(geom,axis=1)>0).all(),'Proxy has degenerate faces')
    normals = np.zeros_like(v)
    for i in range(3):
        np.add.at(normals,faces[:,i],geom)
    # The input mesh's authenticated winding is uniformly inward.
    normals = inputs['outward_sign']*unit(normals)
    db = o3d.t.geometry.RaycastingScene(nthreads=4)
    db.add_triangles(origin,faces.astype(np.uint32))
    target,confidence,views,rows = fitted_normals(v,faces,normals,db,inputs,work,o3d)
    require(np.any(confidence>0),'No qualified consensus observations')
    q,drive,solve = integrate(v,faces,normals,target,confidence,POLICY)
    intersections = {}
    for label,vertices in (('original',origin),('refined',q)):
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(faces))
        intersections[label] = {tuple(sorted(row)) for row in np.asarray(mesh.get_self_intersecting_triangles()).tolist()}
    intersections['new'] = intersections['refined']-intersections['original']
    intersections = {k:len(v) for k,v in intersections.items()}
    # Reuse unchanged connectivity, and evaluate with the same authenticated component sign.
    details,_,_ = topology(q,faces)
    path = out/'refined.ply'
    write_ply(path,q,faces)
    delta = np.linalg.norm(q-v,axis=1)
    numeric = out/'constraints.npz'
    with numeric.open('xb') as stream:
        np.savez_compressed(stream,target=target.astype(np.float32),confidence=confidence.astype(np.float32),
                            views=views,drive=drive.astype(np.float32),displacement=delta.astype(np.float32))
    g.write(out/'refinement.json',dict(identity,inputs=inputs,policy=POLICY,work=work,rows=rows,
        vertices=len(v),faces=len(faces),qualified_vertices=int((confidence>0).sum()),solve=solve,
        displacement_quantiles=np.quantile(delta,[.5,.9,.95,.99,1]).tolist(),topology=details,
        intersecting_face_pairs=intersections,mesh=g.item(path),constraints=g.item(numeric),
        seconds=time.monotonic()-start))
