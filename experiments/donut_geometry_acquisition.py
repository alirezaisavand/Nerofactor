"""Matched Donut acquisition, adapted from the authenticated camera and Sphere transports."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from benchmarks import bell_nero_gate29 as g, sphere_pair as pair
from experiments import acquire_sphere_pair as sphere
from infrastructure.signatures import require

ROOT = g.ROOT
FREEZE = ROOT/'docs/protocols/DONUT_GEOMETRY_ACQUISITION_V1.freeze.json'
PROTOCOL = 'donut-geometry-matched-acquisition-v1'
OUTPUT = Path('/home/isavand/paper/evidence/donut-geometry-matched-acquisition-v1-e25363fd1dbd4f7eae4c56f8ca450137')
DATA = Path('/home/isavand/paper/data/nerf_synthetic/donut')
ORACLE = Path('/home/isavand/paper/evidence/donut-blend-inspection-v2/oracle-geometry-and-frames.npz')
BLENDER = sphere.BLENDER
LIMITS = dict(cpus=16, seconds=172800, kill_grace=30, output_bytes=8*2**30, virtual_GiB=64)
CONTRAST = dict(required_fitting_cameras=45, fraction=.10, min_code_delta=2,
                uncertainty_factor=3., repeat_rms_limit=3., background_rms_limit=2., edge_margin=8)


def cameras(path):
    data = g.read(path)
    K = np.diag([pair.SIZE/(2*np.tan(data['camera_angle_x']/2))]*2+[1.])
    K[:2,2] = pair.SIZE/2
    require(len(data['frames'])==len(pair.ALL),'Unexpected historical camera inventory')
    result = {}
    for i,frame in zip(pair.ALL,data['frames']):
        name=Path(frame['file_path'].replace(chr(92),'/')).stem
        m=np.asarray(frame['transform_matrix'])
        require(name==f'{i:04d}' and m.shape==(4,4) and np.isfinite(m).all(),'Historical frame order changed')
        R=np.diag([1.,-1.,-1.])@m[:3,:3].T
        require(np.linalg.det(R)>.999998 and np.max(abs(R@R.T-np.eye(3)))<2e-6,'Invalid archived camera rotation')
        result[str(i)]=[np.column_stack((R,-R@m[:3,3]/2)).tolist(),K.tolist()]
    return result


def bound(path, identity):
    return dict(path=str(path),identity=g.item(g.check(path,identity)))


def proposal():
    old=ROOT/'docs/protocols/DONUT_CAMERA0_REPRODUCTION_V2.freeze.json'
    camera0=g.read(old)
    paths=camera0['paths']
    readiness=ROOT/'docs/results/publication_gate1/donut-geometry-readiness-v1.json'
    oracle=g.read(readiness)['inputs'][ORACLE.name]
    cam=DATA/'transforms_train.json'
    assets=dict(scene=bound(Path(paths['scene']),camera0['inputs'][paths['scene']]),
                hdr=bound(Path(paths['HDR']),camera0['inputs'][paths['HDR']]),
                poses=bound(cam,camera0['inputs'][paths['camera_JSON']]),
                oracle=bound(ORACLE,{k:oracle[k] for k in ('sha256','bytes')}),
                blender=dict(path=str(BLENDER),identity=g.item(BLENDER)))
    cs=cameras(cam)
    def el(i):
        p=np.asarray(cs[str(i)][0])
        return float((-p[:,:3].T@p[:,3])[2])
    repeat=sorted(pair.FIT,key=el)[::11]
    total=2*(len(pair.ALL)+len(repeat))
    sources={name:g.item(ROOT/name) for name in (
        'experiments/donut_geometry_acquisition.py','experiments/capture_donut_geometry_pair.py',
        'experiments/run_donut_geometry_acquisition.sh','experiments/acquire_sphere_pair.py',
        'benchmarks/sphere_pair.py','benchmarks/bell_nero_gate29.py','experiments/score_sphere_nero.py','docs/protocols/DONUT_GEOMETRY_GENERALIZATION_V1.md',
        'docs/results/donut_camera0_reproduction_v2/render-receipt.json',str(readiness.relative_to(ROOT)),str(old.relative_to(ROOT)))}
    return dict(protocol=PROTOCOL,output=str(OUTPUT),assets=assets,sources=sources,limits=LIMITS,
                runtime={p:version(p) for p in ('numpy','pillow','opencv-python','open3d','scipy')},
                cameras=cs,split=dict(fitting=list(pair.FIT),validation=list(pair.VAL),held=list(pair.HELD)),
                arms=dict(I=0.,A=1.),primary_seed=0,repeat_seed=1,repeats=repeat,contrast=CONTRAST,
                work=dict(renders=total,primary_frames=200,repeat_frames=total-200,
                    pixel_sample_slots=total*pair.SIZE**2*4096,evaluation_rays=len(pair.ALL)*pair.SIZE**2,
                    gpu_calls=0,training_updates=0,checkpoint_reads=0,retries=0))


def jobs(f):
    for seed,views in ((f['primary_seed'],pair.ALL),(f['repeat_seed'],f['repeats'])):
        for i in views:
            for arm in ('I','A'):
                yield i,arm,seed


def authorize(commit,digest):
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==commit
            and not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT),'Expected clean source commit')
    f=g.read(FREEZE)
    require(g.digest(FREEZE)==digest and f==proposal() and not OUTPUT.exists() and not OUTPUT.is_symlink(),
            'Detached freeze or consumed output')
    return dict(commit=commit,freeze_sha256=digest,execution=f)


def rgb8(path):
    import cv2
    bgra=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    require(bgra is not None and bgra.dtype==np.uint16 and bgra.shape==(pair.SIZE,pair.SIZE,4)
            and np.all(bgra[...,3]==65535),'Unexpected linear layout or nonopaque PNG')
    return ((bgra[...,2::-1].astype(np.uint32)*255+32767)//65535).astype(np.uint8)


def verify_outputs(f,out,identity):
    import open3d as o3d
    from PIL import Image
    from scipy.ndimage import binary_dilation,binary_erosion
    from experiments import score_sphere_nero as native

    records=[json.loads(x) for x in (out/'receipt.jsonl').read_text().splitlines()]
    require([(r['camera'],r['arm'],r['seed']) for r in records]==list(jobs(f)),'Incomplete pair capture')
    for row in records:
        name=f"raw/{row['seed']}/{row['arm']}/{row['camera']}.png"
        g.check(out/name,row['file'])
    reference=f['assets']['oracle']
    with np.load(g.check(Path(reference['path']),reference['identity']),allow_pickle=False) as a:
        scene,keep=native.scene(o3d,a['vertices_native'],a['triangles'],4)
    require(scene is not None and keep.all(),'Invalid archived Oracle faces')
    pixels=np.arange(pair.SIZE**2)
    repeats={}
    rows={}
    staged={}
    cal={str(i):f['cameras'][str(i)] for i in pair.FIT+pair.VAL}
    for arm in ('I','A'):
        root=out/'training'/arm
        (root/'sphere').mkdir(parents=True)
        (root/'cameras.json').write_text(json.dumps(cal,sort_keys=True,separators=(',',':')))
        staged[arm]={'cameras.json':g.item(root/'cameras.json')}
    for i in pair.ALL:
        pose,K=map(np.asarray,f['cameras'][str(i)])
        origin,direction=pair.primary(pose,K,pixels)
        rays=np.column_stack((np.broadcast_to(origin,direction.shape),direction)).astype(np.float32)
        depth,_,_=native.cast(scene,rays,o3d,4)
        hit=np.isfinite(depth).reshape(pair.SIZE,pair.SIZE)
        fg=binary_erosion(hit,iterations=2)
        bg=~binary_dilation(hit,iterations=CONTRAST['edge_margin'])
        images=[rgb8(out/f'raw/0/{arm}/{i}.png') for arm in ('I','A')]
        rows[i]=sphere.metrics(*images,fg,bg,0.)
        delta=np.abs(sphere.difference(*images)[fg]).astype(np.uint8)
        # Keep exact thresholdable joint channel counts without retaining every RGB raster in RAM.
        preview=out/'deltas'
        preview.mkdir(exist_ok=True)
        np.save(preview/f'{i}.npy',delta,allow_pickle=False)
        if i in f['repeats']:
            control=[rgb8(out/f'raw/1/{arm}/{i}.png') for arm in ('I','A')]
            repeats[i]=(sphere.rms((sphere.difference(*control)-sphere.difference(*images))[fg])/np.sqrt(2)).tolist()
        if i in pair.FIT+pair.VAL:
            for arm,image in zip(('I','A'),images):
                path=out/'training'/arm/f'sphere/{i}.png'
                Image.fromarray(image).save(path)
                staged[arm][f'sphere/{i}.png']=g.item(path)
    noise=np.max(list(repeats.values()),axis=0)
    threshold=np.maximum(CONTRAST['min_code_delta'],CONTRAST['uncertainty_factor']*noise)
    for i,row in rows.items():
        path=out/'deltas'/f'{i}.npy'
        row['resolved_fraction']=float(np.mean(np.any(np.load(path,allow_pickle=False)>threshold,axis=1)))
        path.unlink()
    (out/'deltas').rmdir()
    passing=sum(rows[i]['resolved_fraction']>=CONTRAST['fraction'] for i in pair.FIT)
    background=np.max([rows[i]['background_rmse'] for i in pair.FIT],axis=0)
    admitted=bool(passing>=CONTRAST['required_fitting_cameras'] and
                  np.all(noise<=CONTRAST['repeat_rms_limit']) and np.all(background<=CONTRAST['background_rms_limit']))
    g.write(out/'acquisition-verification.json',dict(identity,admitted=admitted,passing=passing,
               uncertainty=noise.tolist(),background_max=background.tolist(),repeats=repeats,views=rows,
               receipt=g.item(out/'receipt.jsonl'),evaluation_rays=len(pair.ALL)*pair.SIZE**2))
    if admitted:
        g.write(out/'training-seal.json',dict(identity,material_roles={'I':'isotropic','A':'anisotropic'},
              acquisition=g.item(out/'acquisition-verification.json'),split=f['split'],inputs=staged))
    require(sum(p.stat().st_size for p in out.rglob('*') if p.is_file())<=LIMITS['output_bytes'],'Output ceiling')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('authorization',type=Path)
    args=parser.parse_args()
    auth=g.read(args.authorization)
    require(auth==authorize(auth['commit'],auth['freeze_sha256']),'Exact acquisition authorization required')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))==LIMITS['cpus'],
            'Wrong CPU environment')
    OUTPUT.mkdir(exist_ok=False)
    g.write(OUTPUT/'authorization.json',auth)
    subprocess.run([str(BLENDER),'-b','-t',str(LIMITS['cpus']),'--factory-startup','--disable-autoexec',
                    '--python-exit-code','91','--python',str(ROOT/'experiments/capture_donut_geometry_pair.py'),
                    '--',str(OUTPUT)],check=True)
    verify_outputs(auth['execution'],OUTPUT,dict(protocol=PROTOCOL,commit=auth['commit'],
                   freeze_sha256=auth['freeze_sha256'],authorization_sha256=g.digest(OUTPUT/'authorization.json')))


if __name__=='__main__':
    main()
