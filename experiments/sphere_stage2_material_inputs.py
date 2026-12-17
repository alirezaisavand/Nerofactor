"""Geometry-only receiving fields and archived GGX parameter diagnostics."""
from pathlib import Path

import numpy as np

from benchmarks import bell_nero_gate29 as g, sphere_pair as pair
from benchmarks.bell_geometry_e11 import mesh_arrays
from infrastructure.signatures import require


def material_labels(points,normals):
    """Return authored GGX scales and an unoriented director away from the poles."""
    azimuth=np.cross(np.array([0.,0.,1.]),points)
    tangent=azimuth-(azimuth*normals).sum(-1,keepdims=True)*normals
    length=np.linalg.norm(tangent,axis=-1)
    eligible=length>=.01
    major=np.full_like(tangent,np.nan)
    major[eligible]=np.cross(normals[eligible],tangent[eligible])/length[eligible,None]
    aspect=np.sqrt(.1)
    return dict(base_color=[.800070583820343,0.,.03088020160794258],metallicity=.9,
                ggx_major=.25/aspect,ggx_minor=.25*aspect,major=major,eligible=eligible)


def geometry(mesh_record,threads=4):
    """Authenticate a saved mesh and qualify native normal sign with its saved field."""
    import open3d as o3d
    from benchmarks.bell_geometry_gate102 import topology
    from experiments.score_sphere_nero import scene
    from experiments.sphere_replication_metrics import outward_signs
    v,t=mesh_arrays(g.check(Path(mesh_record['mesh']),mesh_record['identity']))
    db,keep=scene(o3d,v,t,threads)
    require(db is not None,'Empty receiver')
    counts,labels,_=topology(v,t[keep])
    raw=np.load(g.check(Path(mesh_record['sdf']),mesh_record['sdf_identity']),mmap_mode='r',allow_pickle=False)
    signs,qualification=outward_signs(v,t[keep],labels,raw,dict(
        orientation_offset=.004,orientation_sdf_deadband=1e-6,min_orientation_area_fraction=.9))
    return db,signs,dict(topology=counts,orientation=qualification)


def observations(db,signs,pose,k,pixel,rgb,threads=4):
    """Aligned positive-facing reconstructed hits, including unmatched observations."""
    import open3d as o3d
    from experiments.score_sphere_nero import cast
    require(len(rgb)==len(pixel) and rgb.shape[1:]==(3,) and np.isfinite(rgb).all(),'Bad aligned RGB')
    origin,direction=pair.primary(pose,k,pixel)
    rays=np.column_stack((np.broadcast_to(origin,direction.shape),direction)).astype('f4')
    hit,n,ids=cast(db,rays,o3d,threads)
    own=np.flatnonzero(np.isfinite(hit)&(hit>0))
    sign=signs[ids[own]]
    normals=n[own]*sign[:,None]
    good=(sign!=0)&(np.einsum('ij,ij->i',normals,-direction[own])>0)
    ix=own[good]
    counts=dict(requested=len(pixel),miss=len(pixel)-len(own),undefined_orientation=int((sign==0).sum()),
                nonpositive_facing=int(((sign!=0)&~good).sum()),admitted=len(ix))
    return dict(pixel_indices=pixel[ix],position=(origin+hit[ix,None]*direction[ix]).astype('f4'),
                normals=normals[good],outgoing=-direction[ix].astype('f4'),RGB=rgb[ix]),counts


def stage_receivers(reference,f,reader):
    """Prepare matched RGB/geometry inventories after scene-linear admission."""
    from shutil import copyfile

    verdict=g.read(reference/'reference-verification.json')
    require(verdict['same_acquisition_RGB_admitted'],'Unadmitted linear RGB')
    # A shared 270-square point-sampled raster. Each pixel is an original
    # 1080-square pixel center, with no interpolation or radiance mixing.
    rows,cols=np.indices((270,270))
    source_indices=((4*rows+1)*1080+4*cols+1).ravel()
    poses={i:(p,k) for i,p,k in pair.calibration()}
    receipts={}
    for arm,record in f['meshes'].items():
        root=reference/'receivers'/arm
        db,signs,quality=geometry(record)
        counts={}
        copy_at=root/'worker'/'mesh.ply'
        copy_at.parent.mkdir(parents=True)
        copyfile(g.check(Path(record['mesh']),record['identity']),copy_at)
        for i in pair.ALL:
            p,k=poses[i]
            rgb=reader(reference/'original'/'0'/f'{i:04}'/f'combined-{i:04}.exr').astype(np.float64)
            lattice=rgb.reshape(-1,3)[source_indices]
            # Tiny negative interpolation/transport residuals may be clamped only
            # under a fixed absolute threshold. Preserve the original EXR.
            require(float(lattice.min())>=-2e-6,'Material RGB has significant negative radiance')
            negative=int((lattice<0).sum())
            lattice=np.maximum(lattice,0)
            field,count=observations(db,signs,p,k,source_indices,lattice)
            field['pixel_indices']=np.searchsorted(source_indices,field['pixel_indices']).astype(np.int64)
            require(np.array_equal(lattice[field['pixel_indices']],field['RGB']),'Raster transport differs')
            block=root/('held' if i in pair.HELD else 'worker')
            role='fitting' if i in pair.FIT else 'evaluation'
            for sub in ('rgb',role):
                (block/sub).mkdir(parents=True,exist_ok=True)
            np.save(block/'rgb'/f'{i}.npy',lattice.reshape(270,270,3),allow_pickle=False)
            field['linear_rgb']=field.pop('RGB')
            np.savez_compressed(block/role/f'{i}.npz',**field)
            counts[str(i)]=dict(count,negative_RGB_components_clamped=negative)
        worker=root/'worker'
        manifest={p.relative_to(worker).as_posix():g.item(p) for p in sorted(worker.rglob('*')) if p.is_file()}
        held=root/'held'
        held_manifest={p.relative_to(held).as_posix():g.item(p) for p in sorted(held.rglob('*')) if p.is_file()}
        n=sum(counts[str(i)]['admitted'] for i in pair.FIT)
        validation=counts[str(pair.VAL[0])]['admitted']
        # Native compatibility receives a separately verified 24-point panel
        # when the exact optimizer freeze is prepared. The periodic material
        # worker evaluates the fixed validation raster only.
        fit_work=dict(exposures=5120000, native_validation_calls=48*((validation+511)//512),
                      native_shadow_slots=(5120000+2*24+48*validation)*1536)
        from benchmarks.bell_practical_joint_gate23 import index_hash
        receipt=dict(mesh=record['identity'],observations=n,photometric_index_sha256=index_hash(n),
                     counts=counts,geometry=quality,fit_work=fit_work,worker_files=manifest,held_files=held_manifest)
        receipts[arm]=receipt
        g.write(root/'inventory.json',receipt)
    g.write(reference/'receiving-inventory.json',receipts)
