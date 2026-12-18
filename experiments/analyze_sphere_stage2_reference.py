"""Read-only component, radiometric, and geometry inventory audit of the CPU batch."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import sphere_pair as pair
from experiments.train_sphere_stage2_transfer import SIZE
from experiments import prepare_sphere_stage2_transfer as ref
from infrastructure.signatures import require

g=ref.g
ORIGINAL=dict(commit='fd0a440b2e2f38492cc116447aed35e24ef334cd',
              freeze_sha256='e8c28673dc334be4ec557ed544ef794d48281d9538d5f47adc512131c01b26c4')
ANALYSIS=Path(str(ref.OUTPUT)+'-analysis-v1')
STRIDE=23
HDR=Path('/home/isavand/paper/assets/sphere_original/photo_studio_01_4k.hdr')
STRENGTH=.2999999225139618


def hdr_image():
    import cv2
    a=cv2.imread(str(HDR),cv2.IMREAD_UNCHANGED)
    require(a.dtype==np.float32 and a.shape==(2048,4096,3) and np.isfinite(a).all() and (a>=0).all(),
            'Detached HDR raster')
    return a[..., [2,1,0]].copy()


def lookup_numpy(hdr,directions,rotated=False):
    """Pinned Cycles equirectangular convention, bilinear centers and wrapped U."""
    d=directions
    if rotated:
        d=np.stack((d[...,1],-d[...,0],d[...,2]),axis=-1)
    h,w=hdr.shape[:2]
    u=(.5-np.arctan2(d[...,1],d[...,0])/(2*np.pi))%1
    v=np.arccos(np.clip(d[...,2]/np.linalg.norm(d,axis=-1),-1,1))/np.pi
    x,y=u*w-.5,v*h-.5
    x0,y0=np.floor(x).astype(int),np.floor(y).astype(int)
    a,b=(x-x0)[...,None],(y-y0)[...,None]
    upper=(1-a)*hdr[np.clip(y0,0,h-1),x0%w]+a*hdr[np.clip(y0,0,h-1),(x0+1)%w]
    lower=(1-a)*hdr[np.clip(y0+1,0,h-1),x0%w]+a*hdr[np.clip(y0+1,0,h-1),(x0+1)%w]
    return STRENGTH*((1-b)*upper+b*lower)


def read_case(root,light,seed,i,key):
    return ref.linear_rgb(root/light/str(seed)/f'{i:04}'/f'{key}-{i:04}.exr')


def metrics(a,b):
    d=a.astype(np.float64)-b.astype(np.float64)
    return dict(count=d.size//3,RMSE=float(np.sqrt(np.mean(d*d))) if len(d) else None,
                relative_L2=float(np.linalg.norm(d.ravel())/np.linalg.norm(b.ravel())) if np.linalg.norm(b.ravel()) else None)


def validate_original(root):
    auth=g.read(root/'authorization.json')
    f=g.read(root/'freeze.json')
    require(g.digest(root/'freeze.json')==ORIGINAL['freeze_sha256']
            and auth['commit']==ORIGINAL['commit'] and auth['freeze_sha256']==ORIGINAL['freeze_sha256']
            and auth['execution']==f,'Foreign CPU capture')
    execution=g.read(root/'execution.json')
    require((Path(str(root)+'-host-exit-code.txt')).read_text().strip()=='0'
            and execution['exit_code']==0 and all(execution[k]==v for k,v in ORIGINAL.items()),
            'Capture did not complete under the original identity')
    source=Path('/home/isavand/paper/Nerofactor-sphere-phase1')
    require(subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()==ORIGINAL['commit'],
            'Detached capture source')
    for name,item in f['source_versions'].items():
        g.check(source/name,item)
    for name,identity in f['assets'].items():
        require(g.digest(Path(name))==identity,'Detached scene asset')
    rows=[json.loads(x) for x in (root/'receipt.jsonl').read_text().splitlines()]
    require([[r[k] for k in ('camera','light','seed')] for r in rows]==f['jobs'],'Reference inventory differs')
    for row in rows:
        i,light,seed=(row[k] for k in ('camera','light','seed'))
        for name,item in row['files'].items():
            g.check(root/light/str(seed)/f'{i:04}'/name,item)
    verified=g.read(root/'reference-verification.json')
    require(verified['receipt']==g.item(root/'receipt.jsonl') and verified['same_acquisition_RGB_admitted'],
            'Unadmitted original RGB replay')
    return f,rows,verified


def held_panel():
    ids=np.linspace(0,SIZE-1,32,dtype=np.int64)
    y,x=np.meshgrid(ids,ids,indexing='ij')
    return (y*SIZE+x).ravel()


def capture_held_numeric(root,out):
    directory=out/'held-truth'
    directory.mkdir()
    panel=held_panel()
    y,x=np.divmod(panel,SIZE)
    source=(4*y+1)*1080+4*x+1
    for i in pair.HELD:
        fields={}
        for light in ('original','rotated'):
            def select(k):
                return read_case(root,light,0,i,k).reshape(-1,3)[source].astype(np.float64)
            combined=select('combined')
            diffuse=select('diffuse_color')*(select('diffuse_direct')+select('diffuse_indirect'))
            specular=select('glossy_color')*(select('glossy_direct')+select('glossy_indirect'))
            fields[light+'_components']=np.stack((diffuse,specular,combined),axis=1)
            fields[light+'_foreground']=select('depth')[:,0]<1e9
        np.savez_compressed(directory/f'{i}.npz',pixel_indices=panel,**fields)
    return {p.name:g.item(p) for p in directory.iterdir()}


def audit(root,out,normal_reader):
    f,rows,verified=validate_original(root)
    require(not out.exists(),'Fresh file-only audit required')
    out.mkdir()
    hdr=hdr_image()
    coords={i:(p,k) for i,p,k in pair.calibration()}
    rr,cc=np.indices((1080,1080))
    probes=(rr%STRIDE==STRIDE//2)&(cc%STRIDE==STRIDE//2)
    ref_radius=.42813211579326477
    reports=[]
    for row in rows:
        i,light,seed=(row[k] for k in ('camera','light','seed'))
        get=lambda k:read_case(root,light,seed,i,k)
        rgb=get('combined');depth=get('depth')[...,0]
        fg=depth<1e9
        diffuse=get('diffuse_color')*(get('diffuse_direct')+get('diffuse_indirect'))
        specular=get('glossy_color')*(get('glossy_direct')+get('glossy_indirect'))
        env=get('environment')
        value=dict(camera=i,light=light,seed=seed,seconds=row['seconds'],foreground_pixels=int(fg.sum()),
                   foreground_closure=metrics((diffuse+specular+env)[fg],rgb[fg]),
                   background_closure=metrics((diffuse+specular+env)[~fg],rgb[~fg]),
                   diffuse_mean_fg=diffuse[fg].mean(0).tolist(),specular_mean_fg=specular[fg].mean(0).tolist())
        pose,k=coords[i]
        ids=np.flatnonzero(probes&~fg)
        _,d=pair.primary(pose,k,ids)
        bg=env.reshape(-1,3)[ids]
        predicted=lookup_numpy(hdr,d,light=='rotated')
        value['HDR_background_center_diagnostic']=metrics(predicted,bg)
        value['HDR_background_median_abs']=float(np.median(abs(predicted-bg)))
        value['HDR_background_wrong_rotation_control']=metrics(lookup_numpy(hdr,d,light!='rotated'),bg)
        if seed==1:
            repeat={}
            def original(key): return read_case(root,light,0,i,key)
            d0=original('diffuse_color')*(original('diffuse_direct')+original('diffuse_indirect'))
            s0=original('glossy_color')*(original('glossy_direct')+original('glossy_indirect'))
            for name,a,b in [('combined',rgb,original('combined')),('diffuse',diffuse,d0),('specular',specular,s0)]:
                repeat[name]=metrics(a[fg],b[fg])
            value['repeat_foreground']=repeat
        if i in pair.HELD and light=='original' and seed==0:
            normal_path=root/light/str(seed)/f'{i:04}'/f'normal-{i:04}.exr'
            normal=np.frombuffer(subprocess.check_output([str(normal_reader),str(normal_path)]),dtype='<f4').reshape(1080,1080,3)
            norms=np.linalg.norm(normal,axis=-1)
            sample=probes&fg&(abs(norms-1)<1e-4)
            ids=np.flatnonzero(sample)
            origin,d=pair.primary(pose,k,ids)
            z=depth.ravel()[ids]/2
            a=origin+z[:,None]*d/(d@pose[2,:3])[:,None]
            b=origin+z[:,None]*d
            def radial(world):
                length=np.linalg.norm(world,axis=1)
                dot=(world/length[:,None]*normal.reshape(-1,3)[ids]/norms.ravel()[ids,None]).sum(1)
                return dict(radial_abs_p95=float(np.quantile(abs(length-ref_radius),.95)),
                            normal_angle_p95=float(np.quantile(np.degrees(np.arccos(np.clip(dot,-1,1))),.95)))
            value['depth_normal_witness']=dict(points=len(ids),axial=radial(a),range=radial(b))
        reports.append(value)
    rotation=[x for x in reports if x['light']=='rotated' and x['seed']==0]
    require(len(rotation)==len(pair.HELD),'Unseen reference inventory differs')
    orientation_passed=all(x['HDR_background_center_diagnostic']['RMSE']<
                           x['HDR_background_wrong_rotation_control']['RMSE'] for x in rotation)
    inventory=validate_receivers(root,f)
    g.write(out/'radiometric-audit.json',dict(rows=reports,full_raster_verification=g.item(root/'reference-verification.json'),
             RGB_admitted=True,component_closure_full_admitted=verified['component_closure_admitted'],
             all_foreground_component_relative_L2_le_02=all(x['foreground_closure']['relative_L2']<=.02 for x in reports),
             unseen_HDR_rotation_admitted=orientation_passed,
             HDR_lookup_policy='fixed Cycles direction formula, pixel centers, no orientation or exposure fit'))
    g.write(out/'receiving-audit.json',inventory)
    held=capture_held_numeric(root,out)
    np.save(out/'hdr.npy',hdr,allow_pickle=False)
    g.write(out/'seal.json',dict(protocol='sphere-stage2-linear-reference-audit-v1',original=ORIGINAL,source=str(root),
           acquisition_freeze=g.item(root/'freeze.json'),authorization=g.item(root/'authorization.json'),
           execution=g.item(root/'execution.json'),receipt=g.item(root/'receipt.jsonl'),
           reference_verification=g.item(root/'reference-verification.json'),receiving_inventory=g.item(root/'receiving-inventory.json'),
           radiometric_audit=g.item(out/'radiometric-audit.json'),receiving_audit=g.item(out/'receiving-audit.json'),
           output_path=str(out),HDR_identity=g.item(HDR),numeric_HDR=g.item(out/'hdr.npy'),held_numeric=held,
           audit_source=subprocess.check_output(['git','-C',str(ref.ROOT),'rev-parse','HEAD'],text=True).strip(),
           audit_files={name:g.item(ref.ROOT/name) for name in ('experiments/analyze_sphere_stage2_reference.py',
                         'experiments/read_sphere_exr_normal.cpp')},normal_reader=g.item(normal_reader)))
    print('File-only reference audit complete',out)
    require(orientation_passed,'Unseen HDR rotation does not agree with the prescribed mapping')


def validate_receivers(root,f):
    from experiments import train_sphere_stage2_transfer as trainer
    inventory=g.read(root/'receiving-inventory.json')
    masks={}
    for arm in ('N-A','T-A'):
        arm_root=root/'receivers'/arm
        record=inventory[arm]
        require(g.read(arm_root/'inventory.json')==record and record['mesh']==f['meshes'][arm]['identity'],
                'Detached receiving inventory')
        expected=sum(record['counts'][str(c)]['admitted'] for c in pair.FIT)
        require(expected==record['observations'],'Detached fitting count')
        for tag,manifest in (('worker',record['worker_files']),('held',record['held_files'])):
            for name,item in manifest.items():
                g.check(arm_root/tag/name,item)
        masks[arm]={}
        for c in pair.ALL:
            group='held' if c in pair.HELD else 'worker'
            role='fitting' if c in pair.FIT else 'evaluation'
            name=f'{role}/{c}.npz'
            raw=record['held_files' if group=='held' else 'worker_files']
            # Same strict raster, support and unit-normal contract for held data.
            block=dict(splits={'train':[str(c)] if c in pair.FIT else []},counts={str(c):record['counts'][str(c)]['admitted']},
                       data_files=raw)
            if c in pair.HELD:
                # numeric_view excludes held from fitting; read the identical
                # evaluation schema here without attaching it to an optimizer.
                z=g.read(arm_root/'inventory.json')['counts'][str(c)]
                with np.load(arm_root/group/name,allow_pickle=False) as a:
                    ids=a['pixel_indices']
                    require(set(a.files)==trainer.gate23.KEYS and ids.dtype==np.int64 and
                            len(ids)==z['admitted'] and np.array_equal(ids,np.unique(ids)) and
                            ((ids>=0)&(ids<SIZE**2)).all() and
                            all(a[k].shape==(len(ids),3) and np.isfinite(a[k]).all() for k in trainer.gate23.KEYS-{'pixel_indices'}),
                            'Held support drift')
                    require(np.allclose(np.linalg.norm(a['normals'],axis=1),1,atol=2e-5,rtol=0)
                            and np.allclose(np.linalg.norm(a['outgoing'],axis=1),1,atol=2e-6,rtol=0)
                            and ((a['normals']*a['outgoing']).sum(1)>0).all(),'Held geometry domain')
                    rgb=np.load(arm_root/group/'rgb'/f'{c}.npy',allow_pickle=False)
                    require(rgb.shape==(SIZE,SIZE,3) and rgb.dtype==np.float64 and
                            np.isfinite(rgb).all() and (rgb>=0).all(),'Invalid held RGB')
                    np.testing.assert_array_equal(rgb.reshape(-1,3)[ids],a['linear_rgb'])
            else:
                v=trainer.numeric_view(block,{'data':arm_root/group},c)
                ids=v['pixel_indices']
            masks[arm][c]=ids
    counts={}
    for c in pair.ALL:
        a,b=(masks[arm][c] for arm in ('N-A','T-A'))
        depth=read_case(root,'original',0,c,'depth')[...,0][1::4,1::4].ravel()
        truth=depth<1e9
        common=np.intersect1d(a,b,assume_unique=True)
        counts[str(c)]=dict(reference=int(truth.sum()),common=len(common),
              N_A_excess=int((~truth[a]).sum()),T_A_excess=int((~truth[b]).sum()),
              N_A_own=len(a),T_A_own=len(b),common_reference=int(truth[common].sum()))
    return dict(views=counts,inventories={arm:g.item(root/'receivers'/arm/'inventory.json') for arm in inventory},
                total={split:{key:sum(counts[str(c)][key] for c in views)
                              for key in next(iter(counts.values()))}
                       for split,views in [('fitting',pair.FIT),('validation',pair.VAL),('held',pair.HELD)]})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--normal-reader',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ANALYSIS)
    args=parser.parse_args()
    audit(ref.OUTPUT,args.output,args.normal_reader)
