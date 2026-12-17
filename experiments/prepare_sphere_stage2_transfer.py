"""Bind existing Sphere meshes and propose the scene-linear Stage-II acquisition."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_nero_gate29 as g, sphere_pair as pair, sphere_native_continuation as native
from experiments import acquire_sphere_pair as acquisition
from infrastructure.signatures import require

ROOT=g.ROOT
HERE='docs/results/anisotropic_geometry/transfer-stage2-preparation'
FREEZE=ROOT/'docs/protocols/SPHERE_STAGE2_LINEAR_REFERENCE_V1.freeze.json'
OUTPUT=Path('/home/isavand/paper/evidence/sphere-stage2-linear-reference-v1-46002e1a3c5c4866bbb0cd085853523f')
PROTOCOL='sphere-stage2-linear-reference-v1'
G23='docs/protocols/BELL_PRACTICAL_JOINT_GATE23_V2.freeze.json'
ORIGINAL_CONTINUATION=Path(native.OUTPUT)
ORIGINAL_BASELINE=Path('/home/isavand/paper/evidence/sphere-scalar-nero-baseline-v2-91a7f956c7cc4af593da24f21d303616')
CAPTURE='experiments/capture_sphere_stage2_transfer.py'
SOURCE='experiments/prepare_sphere_stage2_transfer.py'


def mesh_inputs():
    baseline=g.read(ROOT/native.BASELINE)
    original=g.read(g.check(Path(baseline['output'])/'analysis/verification.json',baseline['verification']))
    require(original['material_to_arm']['anisotropic']=='N-I','Detached anisotropic assignment')
    completed=ROOT/'docs/results/anisotropic_geometry/native-continuation-v1-scoring-complete/summary.json'
    scored=g.read(completed)
    require(scored['primary']['status']=='promising','Detached T-A geometry score')
    choices={'N-A':(ORIGINAL_BASELINE,'N-I'),'T-A':(ORIGINAL_CONTINUATION,'T-A')}
    output={}
    for arm,(root,archive) in choices.items():
        folder=root/archive/'evaluate'
        receipt=g.read(folder/'evaluation.json')
        row=next(r for r in receipt['steps'] if r['step']==300000)
        mesh=folder/'300000/candidate.ply'
        g.check(mesh,row['mesh'])
        require(receipt['status']=='complete' and receipt['cleanup_verified'] and not row.get('no_supported_surface'),
                'Invalid archived shared-policy endpoint')
        output[arm]=dict(archive_arm=archive,mesh=str(mesh),identity=row['mesh'],evaluation=g.item(folder/'evaluation.json'),
                         sdf=str(folder/'300000/raw-SDF-grid.npy'),
                         sdf_identity=receipt['artifacts']['300000/raw-SDF-grid.npy'],
                         producing_checkpoint=row['checkpoint'],checkpoint_reads=0)
    return output


def jobs():
    # Seed 1 repeats span different elevations prospectively. No recovery output
    # participates in the camera or environment selection.
    repeats=tuple(g.read(acquisition.FREEZE)['repeat_fitting_ids'][::3])
    return [(i,'original',0) for i in pair.ALL]+[(i,'rotated',0) for i in pair.HELD]+[
            (i,'original',1) for i in repeats]+[(i,'rotated',1) for i in pair.HELD[::4]]


def proposal():
    scene=g.read(ROOT/'docs/results/anisotropic_geometry/phase1/scene.json')
    for path,digest in scene['hashes'].items():
        require(g.digest(Path(path))==digest,'Sphere archive differs')
    old=g.read(acquisition.FREEZE)
    sealed=acquisition.OUTPUT/'seal.json'
    require(g.digest(sealed)==native.pilot.baseline.SEAL and g.read(sealed)['contrast_screen'],
            'Detached original Sphere acquisition')
    rows=jobs()
    gate23=g.read(ROOT/G23)
    from experiments.train_sphere_stage2_transfer import boundary_test
    from hashlib import sha256
    files=(CAPTURE,SOURCE,G23,'audits/sphere_blender.py','benchmarks/sphere_pair.py',
           'experiments/acquire_sphere_pair.py','experiments/sphere_stage2_material_inputs.py',HERE+'/sphere-stage2-mesh-feasibility.json','docs/results/anisotropic_geometry/phase1/scene.json',
           'experiments/train_bell_practical_joint_gate23.py','experiments/render_bell_practical_joint_gate23.py',
           'experiments/train_sphere_stage2_transfer.py',
           'docs/results/anisotropic_geometry/native-continuation-v1-scoring-complete/summary.json',
           acquisition.FREEZE.relative_to(ROOT).as_posix())
    return dict(protocol=PROTOCOL,output=str(OUTPUT),source_versions={k:g.item(ROOT/k) for k in files},
                original_acquisition=dict(seal_sha256=native.pilot.baseline.SEAL,
                                          root=str(acquisition.OUTPUT)),assets=scene['hashes'],meshes=mesh_inputs(),
                oracle_geometry=scene['external_mesh'],ocio_tree=old['runtime']['ocio_tree'],
                cycles=scene['cycles'],view=scene['view'],resolution=old['resolution'],
                fitting=list(pair.FIT),validation=list(pair.VAL),held=list(pair.HELD),
                light=dict(rotation_degrees=90,world_axis='Z',both_world_and_point=True),
                jobs=[list(x) for x in rows],admission=dict(agx_RMS_codes_max=3.,component_relative_L2_max=.02),work=dict(renders=len(rows),max_samples=len(rows)*1080**2*4096,
                    gpu=0,optimizer_updates=0,checkpoint_loads=0,receiving_primary_rays=2*100*270**2),
                limits=dict(threads=16,receiver_cpu_threads=4,watchdog_seconds=43200,kill_grace=30,virtual_memory_kib=67108864,
                            output_bytes=32*1024**3,retries=0),
                stage2_recipe_proposal=dict(updates_per_arm=10000,exposures_per_update=512,seed=6033,
                    diffuse_white=.01,owned_checkpoint_loads_per_arm=5,trainer_sha256=sha256(boundary_test().encode()).hexdigest(),recipe=gate23['recipe'],
                    native_training_caps=gate23['training_work'],initial=gate23['ambient_initial'],
                    image=gate23['image'],status='Awaiting linear RGB and receiving-geometry observation seals'))


def authorization(f,commit,digest):
    return dict(protocol=PROTOCOL,commit=commit,freeze_sha256=digest,launches=1,retries=0,execution=f)


def linear_rgb(path):
    """OpenCV transports 32-bit single-layer EXRs without color transforms."""
    os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'
    import cv2
    import numpy as np
    array=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    require(array is not None and array.dtype==np.float32 and array.ndim==3 and array.shape[2] in (3,4)
            and np.isfinite(array).all(),'Invalid float32 EXR '+str(path))
    return array[:,:,[2,1,0]]


def verify_references(f):
    from PIL import Image
    import numpy as np
    rows=[json.loads(line) for line in (OUTPUT/'receipt.jsonl').read_text().splitlines()]
    require([[r[k] for k in ('camera','light','seed')] for r in rows]==f['jobs'],'Capture inventory differs')
    results=[]
    seal=acquisition.OUTPUT/'seal.json'
    require(g.digest(seal)==f['original_acquisition']['seal_sha256'],'Detached archived RGB identity')
    archived=g.read(seal)['files']
    for row in rows:
        i,light,seed=(row[k] for k in ('camera','light','seed'))
        folder=OUTPUT/light/str(seed)/f'{i:04}'
        for name,item in row['files'].items():
            g.check(folder/name,item)
        def read(key):
            rgb=linear_rgb(folder/f'{key}-{i:04}.exr')
            require(rgb.shape==(1080,1080,3),'Unexpected EXR dimensions')
            return rgb.astype(np.float64)
        captured=read('combined')
        diffuse=read('diffuse_color')*(read('diffuse_direct')+read('diffuse_indirect'))
        specular=read('glossy_color')*(read('glossy_direct')+read('glossy_indirect'))
        residual=float(np.linalg.norm((captured-diffuse-specular-read('environment')).ravel())/
                       max(np.linalg.norm(captured.ravel()),1e-12))
        code_rms=None
        if light=='original' and seed==0:
            name=f'raw/0/A/{i}.png'
            with Image.open(folder/'agx.png') as recaptured, Image.open(g.check(acquisition.OUTPUT/name,archived[name])) as old:
                delta=np.asarray(recaptured.convert('RGB'),dtype=float)-np.asarray(old.convert('RGB'),dtype=float)
                code_rms=float(np.sqrt(np.mean(delta*delta)))
        results.append(dict(camera=i,light=light,seed=seed,RGB_code_RMS=code_rms,
                            component_relative_L2_closure=residual))
    admitted=all(r['RGB_code_RMS'] is None or r['RGB_code_RMS']<=3 for r in results)
    components=all(r['component_relative_L2_closure']<=.02 for r in results)
    g.write(OUTPUT/'reference-verification.json',dict(same_acquisition_RGB_admitted=admitted,
                 component_closure_admitted=components,rows=results,receipt=g.item(OUTPUT/'receipt.jsonl')))
    require(admitted,'Linear capture replay exceeds the RGB repeat allowance')


def execute(commit,digest,auth):
    require(acquisition.git('rev-parse','HEAD')==commit,'Wrong source')
    require(not acquisition.git('status','--porcelain','--untracked-files=all'),'Dirty source')
    f=g.read(FREEZE)
    require(g.digest(FREEZE)==digest and f==proposal() and not OUTPUT.exists() and not OUTPUT.is_symlink(),
            'Wrong Sphere Stage-II capture freeze')
    require(g.read(auth)==authorization(f,commit,digest),'Exact reference acquisition approval required')
    OUTPUT.mkdir()
    (OUTPUT/'authorization.json').write_bytes(auth.read_bytes())
    (OUTPUT/'freeze.json').write_bytes(FREEZE.read_bytes())
    stamp=monotonic()
    with (OUTPUT/'console.txt').open('x') as log:
        run=subprocess.run([str(acquisition.BLENDER),'-b','/home/isavand/paper/assets/sphere_original/sphere.blend1',
                           '--threads','16','--python-exit-code','1','--python',str(ROOT/CAPTURE),'--',str(OUTPUT)],
                           check=False,stdout=log,stderr=subprocess.STDOUT)
    code=run.returncode
    try:
        if not code:
            verify_references(f)
            from experiments.sphere_stage2_material_inputs import stage_receivers
            stage_receivers(OUTPUT,f,linear_rgb)
            require(sum(p.stat().st_size for p in OUTPUT.rglob('*') if p.is_file())<=f['limits']['output_bytes'],
                    'Stage-II references and receiving inputs exceed output cap')
    except Exception:
        code=1
        raise
    finally:
        g.write(OUTPUT/'execution.json',dict(seconds=monotonic()-stamp,exit_code=code,
                                             commit=commit,freeze_sha256=digest))
    sys.exit(code)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit',required=True)
    parser.add_argument('--freeze-sha256',required=True)
    parser.add_argument('--authorization',type=Path,required=True)
    args=parser.parse_args()
    execute(args.commit,args.freeze_sha256,args.authorization)
