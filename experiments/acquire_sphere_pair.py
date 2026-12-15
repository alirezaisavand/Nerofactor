"""One prospective Cycles batch, including a training-only RGB export and contrast check."""
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

import numpy as np
import PIL
from PIL import Image

from audits.sphere_registration import contour, evaluated, DOC
from benchmarks import sphere_pair as pair
from benchmarks.sphere_pair import check, digest

ROOT=Path(__file__).resolve().parents[1]
MATERIAL_IDS=('I','A')
FREEZE=ROOT/'docs/protocols/SPHERE_MATCHED_ACQUISITION_V1.freeze.json'
PROTOCOL='sphere-matched-acquisition-v1'
OUTPUT=Path('/home/isavand/paper/evidence/sphere-matched-v1-63d57532cf944179ba3cdf2f92575614')
BLENDER=Path('/home/isavand/paper/tools/blender-4.5.16-portable/blender-4.5.16-linux-x64/blender')
FILES=('benchmarks/__init__.py','benchmarks/sphere_pair.py','audits/__init__.py','audits/sphere_blender.py',
       'audits/sphere_registration.py','experiments/__init__.py','experiments/acquire_sphere_pair.py',
       'experiments/capture_sphere_blender.py','experiments/run_sphere_pair.sh',
       'docs/results/anisotropic_geometry/phase1/scene.json')


def proposal():
    scene=json.loads((DOC/'scene.json').read_bytes())
    for path,h in scene['hashes'].items():
        check(digest(Path(path))==h,'Blender dependency differs '+path)
    evaluated()
    ocio=BLENDER.parent/'4.5/datafiles/colormanagement'
    palette={str(p.relative_to(ocio)):digest(p) for p in sorted(ocio.rglob('*')) if p.is_file()}
    check('config.ocio' in palette,'Missing color transform')
    cams=sorted((float(-p[2,2]),i) for i,p,k in pair.calibration() if i in pair.FIT)
    repeats=[cams[i][1] for i in range(0,len(cams),11)]
    size=pair.SIZE
    total=2*(len(pair.ALL)+len(repeats))
    return dict(protocol=PROTOCOL,output=str(OUTPUT),sources={k:digest(ROOT/k) for k in FILES},
                assets=scene['hashes'],mesh=scene['external_mesh'],resolution=[size,size],
                fitting=list(pair.FIT),validation=list(pair.VAL),held=list(pair.HELD),
                camera_bytes=hashlib.sha256(pair.camera_bytes()).hexdigest(),
                arms={'I':0,'A':1},seed=0,repeat_seed=1,repeat_fitting_ids=repeats,
                renderer=scene['cycles'],view=scene['view'],output_format=scene['output'],
                runtime=dict(python=platform.python_version(),binary=digest(Path(sys.executable)),
                             numpy=np.__version__,pillow=PIL.__version__,machine=platform.machine(),
                             blender=scene['build'],ocio_tree=hashlib.sha256(
                                 json.dumps(palette,sort_keys=True).encode()).hexdigest()),
                limits=dict(cpus=16,wall_seconds=172800,grace=30,bytes=8*1024**3,
                            virtual_bytes=64*1024**3,retries=0),
                work=dict(renders=total,primary_images=200,diagnostic_repeats=total-200,
                          sample_ceiling=total*size*size*4096,GPU=0,training=0,checkpoint_reads=0),
                contrast=dict(required_fitting_cameras=45,fraction=.1,min_code_delta=2,
                              uncertainty_factor=3,repeat_rms_limit=3.,background_rms_limit=2.))


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def authorization(commit,freeze):
    check(git('rev-parse','HEAD')==commit and not git('status','--porcelain','--untracked-files=all'),
          'Expected clean authorized commit')
    check(digest(FREEZE)==freeze,'Wrong freeze')
    f=json.loads(FREEZE.read_bytes())
    check(f==proposal(),'Execution identity mismatch')
    check(not OUTPUT.exists() and not OUTPUT.is_symlink(),'Consumed output')
    return dict(commit=commit,freeze_sha256=freeze,execution=f)


def write(path,data):
    with path.open('x') as stream:
        json.dump(data,stream,indent=2,sort_keys=True,allow_nan=False)


def item(path):
    return dict(bytes=path.stat().st_size,sha256=digest(path))


def image(i,arm,seed):
    with Image.open(OUTPUT/'raw'/str(seed)/arm/f'{i}.png') as im:
        check(im.mode=='RGBA' and im.size==(pair.SIZE,pair.SIZE) and im.getchannel('A').getextrema()==(255,255),
              'Unexpected PNG transport')
        return np.array(im.convert('RGB'))


def difference(a,b):
    return a.astype(np.float64)-b


def rms(x):
    return np.sqrt(np.mean(x*x,axis=0))


def metrics(a,b,fg,bg,threshold):
    delta=difference(a,b)
    row=dict(foreground=int(fg.sum()),background_interior=int(bg.sum()),
             above=float(np.mean(np.any(abs(delta[fg])>threshold,axis=1))),
             foreground_rmse=rms(delta[fg]).tolist(),background_rmse=rms(delta[bg]).tolist())
    for arm,img in [('I',a),('A',b)]:
        intensity=img@np.array([.2126,.7152,.0722])
        peak=np.where(fg,intensity,-1).argmax()
        y,x=np.unravel_index(peak,fg.shape)
        bright=(intensity>=intensity[y,x]*.5)&fg
        left=np.flatnonzero(~bright[y,:x])
        right=np.flatnonzero(~bright[y,x:])
        width=int(x+right[0]-(left[-1]+1)) if len(left)*len(right) else None
        row[arm]=dict(half_peak_pixels=int(bright.sum()),horizontal_peak_chord=width,
                      mean_rgb=img[fg].mean(0).tolist(),
                      codes_at_rails=int(np.count_nonzero((img[fg]==0)|(img[fg]==255))))
    return row


def analyze(f, *, summary_only=False):
    check(f['arms']=={'I':0,'A':1}, 'Unknown Sphere material assignments')
    receipt=[json.loads(l) for l in (OUTPUT/'receipt.jsonl').read_text().splitlines()]
    expected={(i,arm,s) for arm in MATERIAL_IDS for s,ids in [(0,pair.ALL),(1,f['repeat_fitting_ids'])] for i in ids}
    check(len(receipt)==len(expected)==f['work']['renders'],'Missing renders')
    for r in receipt:
        i,arm,s=r['camera'],r['arm'],r['seed']
        expected.remove((i,arm,s))
        check(digest(OUTPUT/'raw'/str(s)/arm/f'{i}.png')==r['sha256'],'Altered image')
    vertices,triangles=evaluated()
    poses=list(pair.calibration())
    policy=f['contrast']
    noise=[]
    for i,p,k in poses:
        if i in f['repeat_fitting_ids']:
            fg=contour(vertices,triangles,p,k)
            errors={arm:difference(image(i,arm,0),image(i,arm,1))[fg] for arm in MATERIAL_IDS}
            noise.append(dict(id=i,I=rms(errors['I']).tolist(),A=rms(errors['A']).tolist(),
                              paired=(rms(errors['A']-errors['I'])/np.sqrt(2)).tolist()))
    sigma=np.max([r['paired'] for r in noise],axis=0)
    threshold=np.maximum(policy['min_code_delta'],policy['uncertainty_factor']*sigma)
    if not summary_only:
        for arm in MATERIAL_IDS:
            root=OUTPUT/'training'/arm
            (root/'sphere').mkdir(parents=True)
            (root/'cameras.json').write_bytes(pair.camera_bytes())
    angles=np.arange(8)*np.pi/4
    sites=vertices[(vertices @ np.stack((np.cos(angles),np.sin(angles),np.full(8,.3)))).argmax(0)]
    samples=[[] for _ in sites]
    records=[]
    for i,p,k in poses:
        by_material={arm:image(i,arm,0) for arm in MATERIAL_IDS}
        a,b=by_material['I'],by_material['A']
        if not summary_only and i not in pair.HELD:
            for arm,u in by_material.items():
                dest=OUTPUT/'training'/arm/'sphere'/f'{i}.png'
                Image.fromarray(u).save(dest)
                with Image.open(dest) as png:
                    check(png.mode=='RGB' and np.array_equal(np.asarray(png),u),'Training RGB changed')
        if i in pair.FIT:
            for site,obs in zip(sites,samples):
                wo=-p[:,:3].T@p[:,3]-site
                if wo@site > .35*np.linalg.norm(wo)*np.linalg.norm(site):
                    u=k@(p[:,:3]@site+p[:,3])
                    px,py=np.floor(u[:2]/u[2]).astype(int)
                    obs.append([img[py-1:py+2,px-1:px+2].mean((0,1)) for img in (a,b)])
        fg=contour(vertices,triangles,p,k)
        # Only for evaluation. Exclude the antialiased boundary from background diagnostics.
        y,x=np.ogrid[:pair.SIZE,:pair.SIZE]
        bg=(x+.5-540)**2+(y+.5-540)**2>360**2
        row=metrics(a,b,fg,bg,threshold)
        row.update(id=i,elevation_deg=float(np.rad2deg(np.arcsin(np.clip(-p[2,2],-1,1)))))
        records.append(row)
    fit=[r for r in records if r['id'] in pair.FIT]
    count=sum(r['above']>=policy['fraction'] for r in fit)
    stable=(float(max(sigma))<=policy['repeat_rms_limit'] and
            max(max(r['background_rmse']) for r in fit)<=policy['background_rms_limit'])
    patches=[]
    for site,obs in zip(sites,samples):
        check(len(obs)>1,'Missing fitting patch')
        a,b=np.array(obs).transpose(1,0,2)
        gain=(a*b).sum(0)/np.maximum((a*a).sum(0),1e-12)
        patches.append(dict(point=site.tolist(),views=len(obs),rgb_gain=gain.tolist(),
                            original_rms=rms(a-b).tolist(),residual_rms=rms(a*gain-b).tolist()))
    summary=dict(fixed_width_gain_profiles=patches,noise=noise,threshold=threshold.tolist(),cameras=records,passing_fitting=count,
                 stable=stable,contrast_screen=stable and count>=policy['required_fitting_cameras'])
    if summary_only:
        return summary
    write(OUTPUT/'summary.json',summary)
    files={str(p.relative_to(OUTPUT)):item(p) for p in OUTPUT.rglob('*') if p.is_file()}
    check(sum(v['bytes'] for v in files.values())+1024**2<f['limits']['bytes'],'Output cap')
    write(OUTPUT/'seal.json',dict(files=files,contrast_screen=summary['contrast_screen'],
                                  render_seconds=sum(r['seconds'] for r in receipt)))


def main():
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))<=16,'CPU boundary')
    auth=json.loads(Path(os.environ['SPHERE_PAIR_AUTH']).read_bytes())
    check(auth==authorization(auth['commit'],auth['freeze_sha256']),'Authorization differs')
    OUTPUT.mkdir(exist_ok=False)
    write(OUTPUT/'authorization.json',auth)
    for s in ('0','1'):
        for a in ('I','A'):
            (OUTPUT/'raw'/s/a).mkdir(parents=True)
    start=time.monotonic()
    cmd=[BLENDER,'-b','--factory-startup','--disable-autoexec','-t','16',
         '/home/isavand/paper/assets/sphere_original/sphere.blend1','--python-exit-code','1',
         '-P',ROOT/'experiments/capture_sphere_blender.py','--',OUTPUT]
    try:
        with (OUTPUT/'blender.log').open('x') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        analyze(auth['execution'])
    except BaseException:
        (OUTPUT/'failure.txt').write_text(traceback.format_exc())
        raise
    print('Finished',OUTPUT,'seconds',time.monotonic()-start)


if __name__=='__main__':
    main()
