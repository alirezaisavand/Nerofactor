"""Complete only missing L1 foreground rays, then stage RGB-only geometry inputs."""
from pathlib import Path
import time
import shutil

import numpy as np
from PIL import Image

from benchmarks import bell_practical_gate22_v2 as b
from benchmarks.donut_recovery_v1 import numeric
from experiments import bell_illumination_reference_gate15 as reference
from experiments.donut_reconstructed_geometry_v1 import save

require = b.require


def rows(f, geo, refs, camera):
    row = f['inventory'][str(camera)]
    with np.load(b.check(geo/f'rays/{camera}.npz',row['rays']),allow_pickle=False) as z:
        rays={k:z[k] for k in ('hit','directions')}
    with np.load(b.check(geo/f'labels/{camera}.npz',row['labels']),allow_pickle=False) as z:
        labels={k:z[k] for k in ('pixel_indices','normals','position')}
    old = numeric(b.check(refs/f'camera-{camera}.npz', row['reference']))
    ids = b.partition(rays['hit'], labels['pixel_indices'], old['pixels'])
    require(len(ids) == row['missing'] and b.indices_hash(ids) == row['missing_sha256'], 'Missing IDs changed')
    return rays, labels, old, ids


def reference_images(f, args, out):
    import torch
    from benchmarks.generate_bell_e11 import run_with_cleanup
    from infrastructure.stage_sources import activate, PINS
    from infrastructure.verified_ray_backend import load
    geo, refs = Path('/inputs/oracle'), Path('/inputs/references')
    reused=Path('/inputs/reused')
    reference.validate_runtime((geo,refs,reused,Path('/authorization.json')))
    require(load('predicate_fp64', f['image']) == f['backend'], 'Visibility backend differs')
    activate('material', PINS['material'])
    from raytracing import RayTracer
    require(torch.__version__ == '1.8.1+cu111' and torch.cuda.device_count() == 1 and
            torch.cuda.get_device_name(0) == 'NVIDIA A100 80GB PCIe', 'Unexpected runtime')
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.25)
    v, faces = b.light.parent.g.mesh_arrays(b.check(geo/'mesh.ply', f['eval_files']['mesh.ply']))
    bounds = np.stack((v.min(0), v.max(0))).astype(float)
    b.check(refs/'receipt.json', f['reference_receipt'])
    for name,identity in f['reused_execution']['files'].items():
        b.check(reused/name,identity)
    integrate = reference.make_integrator(('true',))
    counters = dict(independent_shadow_directions=0, independent_BRDF_point_directions=0)
    start = time.monotonic()
    require(all(not row['refined'] for row in f['reused_cameras'].values()),'Unexpected consumed refinement')
    report = dict(status='incomplete', commit=args.commit,freeze_sha256=args.freeze_sha256,
                  authorization_sha256=args.authorization_sha256,cameras={}, counters=counters,reused_execution=f['reused_execution'])
    for name in ('patches','linear','images'):
        (out/name).mkdir()

    def charge(key, n):
        require(time.monotonic()-start < f['reference_seconds']-60 and
                counters[key]+n <= f['direction_slots'], 'Acquisition work limit reached')
        counters[key] += n

    def work():
        tracer = RayTracer(v.astype(np.float32), faces.astype(np.int32))
        refined = 0
        for camera in range(10):
            for group,suffix in (('patches','npz'),('linear','npy'),('images','png')):
                name=f'acquisition/{group}/{camera}.{suffix}'
                source=b.check(reused/name,f['reused_files'][name])
                target=out/group/f'{camera}.{suffix}'
                shutil.copyfile(source,target)
                b.check(target,f['reused_files'][name])
            report['cameras'][str(camera)]=dict(f['reused_cameras'][str(camera)],provenance='original-v1')
            rgb=np.load(out/'linear'/f'{camera}.npy',allow_pickle=False)
            png=np.asarray(Image.open(out/'images'/f'{camera}.png'))
            rays,_,_,_=rows(f,geo,refs,camera)
            report['cameras'][str(camera)]['segmentation']=b.mask_diagnostics(rgb,png,rays['hit'])
        for camera in range(10,128):
            rays, labels, old, ids = rows(f,geo,refs,camera)
            ix = np.searchsorted(labels['pixel_indices'],ids)
            n, p = labels['normals'][ix], labels['position'][ix]
            wo = -rays['directions'][ids].astype(float)
            wo /= np.linalg.norm(wo,axis=1,keepdims=True)
            require(((n*wo).sum(1)>0).all(), 'Undefined true foreground BRDF')
            view = dict(position=p,normals=n,outgoing=wo,pixel_indices=ids)
            material = b.light.parent.g.analytic(p,n,bounds)

            def fetch(selected, grid, kind):
                with torch.no_grad():
                    z = integrate(view, {'true':material}, selected['rows'], grid, tracer,torch,charge)
                z['components'] = np.moveaxis(z['components'],0,1)
                return z

            patch, refined_ids, _ = reference.paired(ids,fetch,('true',),refined,f['max_refined'])
            refined += len(refined_ids)
            rgb,png,gates = b.assemble(rays['hit'],old,patch)
            save(out/'patches'/f'{camera}.npz',patch)
            np.save(out/'linear'/f'{camera}.npy',rgb,allow_pickle=False)
            Image.fromarray(png).save(out/'images'/f'{camera}.png')
            report['cameras'][str(camera)] = dict(refined=refined_ids, convergence=gates,provenance='continuation-v2',
                segmentation=b.mask_diagnostics(rgb,png,rays['hit']))
            require(sum(x.stat().st_size for x in out.rglob('*') if x.is_file()) < f['reference_bytes'],
                    'Acquisition storage limit reached')
        work_count = b.light.angular_work(f['new_missing_total'],refined,1)['shadow_directions']
        require(all(v == work_count for v in counters.values()), 'Incomplete acquisition accounting')

    try:
        run_with_cleanup(work,torch)
        report.update(status='complete', cleanup_verified=True)
        report['outputs']={str(path.relative_to(out)):b.item(path) for path in sorted(out.rglob('*')) if path.is_file()}
    except BaseException as exc:
        report.update(error=dict(type=type(exc).__name__,message=str(exc)))
        raise
    finally:
        b.write(out/'receipt.json',report)


def stage(f, args, root):
    from benchmarks.bell_geometry_gate10_v1 import training_calibration,read_staged
    geo,refs = Path(f['acquisition'])/'geometry',Path(f['reference_root'])
    out = root/'acquisition'
    receipt = b.read(out/'receipt.json')
    require(receipt['status']=='complete' and receipt['cleanup_verified'] and
            receipt['reused_execution']==f['reused_execution'] and
            all(receipt[k]==getattr(args,k) for k in ('commit','freeze_sha256','authorization_sha256')) and
            len(receipt['cameras'])==128,'Acquisition identity incomplete')
    train = root/'training'
    masks = train/'bell/masks_train'

    scoped = f['splits']['train']+f['splits']['validation']
    records = {}
    artifacts = {}
    refinements = 0
    diagnostics = {}
    staged_images = {}
    for c in range(128):
        rays,_,old,ids = rows(f,geo,refs,c)
        for group,suffix in (('patches','npz'),('linear','npy'),('images','png')):
            name=f'{group}/{c}.{suffix}'
            b.check(out/name,receipt['outputs'][name])
            if c<10:
                b.check(out/name,f['reused_files']['acquisition/'+name])
        patch = numeric(out/'patches'/f'{c}.npz')
        grids=patch['grids']
        high=np.all(grids==np.asarray(b.light.HIGH)[:,None],axis=0)
        low=np.all(grids==np.asarray(b.light.BASE)[:,None],axis=0)
        require(grids.shape==(2,len(ids)) and (high|low).all() and int(high.sum())<=b.light.MAX_VIEW
                and np.array_equal(np.sort(receipt['cameras'][str(c)]['refined']),ids[high])
                and patch['visibility'].shape==grids.shape and
                ((patch['visibility']>=0)&(patch['visibility']<=grids**2)).all(),'Patch grids or visibility differ')
        refinements+=int(high.sum())
        rgb,png,gates = b.assemble(rays['hit'],old,patch)
        require(np.array_equal(rgb,np.load(out/'linear'/f'{c}.npy',allow_pickle=False)) and
                np.array_equal(png,np.asarray(Image.open(out/'images'/f'{c}.png'))), 'Saved image replay differs')
        diagnostics[str(c)]=b.mask_diagnostics(rgb,png,rays['hit'])
        require(diagnostics[str(c)]==receipt['cameras'][str(c)]['segmentation'] and
                receipt['cameras'][str(c)]['provenance']==('original-v1' if c<10 else 'continuation-v2'),
                'Mask diagnostics or provenance changed')
        for path in (out/'patches'/f'{c}.npz',out/'linear'/f'{c}.npy',out/'images'/f'{c}.png'):
            artifacts[str(path.relative_to(out))]=b.item(path)
        if str(c) in scoped:
            staged_images[str(c)]=(png,b.linear_mask(rgb))
    work=b.light.angular_work(f['new_missing_total'],refinements,1)['shadow_directions']
    require(refinements<=f['max_refined'] and receipt['counters']==dict(independent_shadow_directions=work,
            independent_BRDF_point_directions=work),'Acquisition work replay differs')
    sufficient=all(row['linear_sufficient'] for row in diagnostics.values())
    b.write(root/'segmentation-verification.json',dict(cameras=diagnostics,linear_masks_admitted=sufficient,
                acquisition_receipt=b.item(out/'receipt.json'),geometry_started=False))
    verified=dict(receipt=b.item(out/'receipt.json'),files=artifacts,
                  reused_execution=f['reused_execution'],linear_masks_admitted=sufficient,
                  segmentation=b.item(root/'segmentation-verification.json'))
    if not sufficient:
        b.write(root/'acquisition-verified.json',verified)
        require(False,'Complete acquisition preserved; linear-image mask ambiguity blocks geometry')
    masks.mkdir(parents=True)
    for c,(png,mask) in staged_images.items():
        for path,im in ((train/'bell'/f'{c}.png',png),(masks/f'{c}.png',mask.astype('uint8')*255)):
            Image.fromarray(im).save(path)
            records[str(path.relative_to(train))]=b.item(path)
    cal=b.check(geo/'calibrations-safe.npz',f['eval_files']['calibrations-safe.npz'])
    np.savez(train/'calibrations.npz',**training_calibration(cal,scoped))
    read_staged(dict(f,train_files=records),train)
    b.write(root/'staged.json',records)
    b.write(root/'acquisition-verified.json',dict(verified,training_manifest=b.item(root/'staged.json'),
            calibration=b.item(train/'calibrations.npz')))
