"""Fitting-image predictions, offline depth reliability and RGB-only packing."""
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
from PIL import Image

from experiments import run_smoothcylinder_normal as p
from experiments import smoothcylinder_depth_score as depth
from experiments import stablenormal_gate36 as stable, stablenormal_gate36_v2 as replay
from infrastructure.signatures import require

g=p.g
S=p.transfer.pair.SIZE
FIT=p.transfer.pair.FIT
GATE=dict(minimum_pixels=1024,minimum_views=12,coverage=.90,view_pass_fraction=.80,
          top_cap=dict(median=20.,p90=40.),sidewall=dict(median=25.,p90=45.))


def check_inputs(f):
    audit=g.read(g.check(p.ROOT/p.transfer.AUDIT,f['acquisition_inputs']))
    serialized,_=p.transfer.camera_transport(audit)
    require(hashlib.sha256(serialized).hexdigest()==f['arms']['T-A']['files']['cameras.json']['sha256'],
            'Detached Smoothcylinder calibration')
    for name,item in f['prior']['fit_depth'].items():
        g.check(Path(f['input_root'])/name,item)
    require(len(f['prior']['fit_depth'])==len(FIT) and f['prior']['gate']==GATE,'Changed reliability inventory')


def checked_normal(folder,record):
    path=g.check(folder/record['path'],record['identity'])
    with np.load(path,allow_pickle=False) as z:
        raw,valid=z['normal_model'],z['valid']
    require(raw.shape==(S,S,3) and raw.dtype==np.float32 and valid.shape==(S,S)
            and valid.dtype==np.bool_ and np.isfinite(raw).all() and (raw[~valid]==0).all()
            and int(valid.sum())==record['valid'],'Detached normal export')
    return raw,valid


def predict(f,args,root):
    import torch
    from experiments import bear_normal_gate37_targets as gate37
    from experiments.stablenormal_gate36_native import predictor

    attached=f['prior']['model_freeze']
    v=replay.plan(attached['sha256'])
    require(v['inference']==f['prior']['inference'],'StableNormal settings differ')
    gate37.check_prediction_runtime(v)
    stable.model_files(v)
    gate37.prediction_imports(v)
    device=torch.device('cuda:0')
    folder=root/'predictions'
    folder.mkdir()
    log=folder/'timings.jsonl'
    infer,timing=replay.measure(torch,device,log,'model-load',lambda:predictor(v,torch))
    records={}
    written=0
    for i in FIT:
        file=root/'rgb/sphere'/f'{i}.png'
        key=f'sphere/{i}.png'
        image=stable.rgb_image(dict(path=str(file),identity=f['arms']['T-A']['files'][key]))
        require(image.size==(S,S),'Changed training-image raster')
        seed=int(v['inference']['seed'])+i
        result,timer=replay.measure(torch,device,log,str(i),lambda:
            replay.run_image(infer,torch,device,image,seed,v['inference']))
        raw,valid=result
        path=folder/f'{i}.npz'
        with path.open('xb') as stream:
            np.savez_compressed(stream,normal_model=raw,valid=valid)
        item=g.item(path)
        records[str(i)]=dict(path=path.name,identity=item,valid=int(valid.sum()),seed=seed,
                             rgb=f['arms']['T-A']['files'][key],timing=timer)
        written+=item['bytes']
        require(written<=p.MAX_PREDICTION_BYTES,'Prediction storage ceiling')
    g.write(folder/'receipt.json',dict(identity=p.identity(args),records=records,calls=len(records),model_load=timing))


def assess(raw,valid,ref,regions,k,pose):
    converted,_=stable.model_to_world(raw,pose)
    y,x=np.indices(valid.shape)
    v=np.stack(((x+.5-k[0,2])/k[0,0],(y+.5-k[1,2])/k[1,1],np.ones_like(x)),axis=-1)
    facing=(np.sum(raw*v,axis=-1)/np.linalg.norm(v,axis=-1))>=p.training.FACING_MIN
    rows={}
    for name,domain in regions.items():
        qualified=domain&np.isfinite(ref).all(axis=-1)
        common=qualified&valid&facing
        count=int(qualified.sum())
        angles=stable.angle(ref[common],converted[common])
        rows[name]=dict(reference=count,count=int(common.sum()),
            valid=int((qualified&valid).sum()),coverage=float(common.sum()/count) if count else None,
            median=float(np.median(angles)) if len(angles) else None,
            p90=float(np.percentile(angles,90)) if len(angles) else None,
            p95=float(np.percentile(angles,95)) if len(angles) else None)
    return rows


def decision(rows):
    result={}
    for name in ('top_cap','sidewall'):
        usable=[r[name] for r in rows.values() if r[name]['reference']>=GATE['minimum_pixels']]
        limits=GATE[name]
        ok=[x for x in usable if x['coverage']>=GATE['coverage'] and x['median']<=limits['median']
            and x['p90']<=limits['p90']]
        result[name]=dict(eligible_cameras=len(usable),passing_cameras=len(ok),
            reference=sum(x['reference'] for x in usable),qualified_predictions=sum(x['count'] for x in usable),
            median_of_view_medians=statistics.median(x['median'] for x in usable if x['count'])
                if any(x['count'] for x in usable) else None,
            passed=len(usable)>=GATE['minimum_views'] and len(ok)>=GATE['view_pass_fraction']*len(usable))
    return all(x['passed'] for x in result.values()),result


def admit(f,args,root):
    folder=root/'predictions'
    r=g.read(folder/'receipt.json')
    require((root/'predict-exit-code.txt').read_text().strip()=='0'
            and r['identity']==p.identity(args) and r['calls']==len(FIT)
            and set(r['records'])==set(map(str,FIT)),'Detached fitting-only prediction inventory')
    cams=json.loads((g.check(root/'rgb/cameras.json',f['arms']['T-A']['files']['cameras.json'])).read_text())
    rows={}
    examples={}
    for i in FIT:
        key=f'depth/Image{i:04}.png'
        record=r['records'][str(i)]
        require(record['rgb']==f['arms']['T-A']['files'][f'sphere/{i}.png']
                and record['seed']==6033+i,'Detached image or seed')
        raw,valid=checked_normal(folder,record)
        pose,k=map(np.asarray,cams[str(i)])
        with Image.open(g.check(Path(f['input_root'])/key,f['prior']['fit_depth'][key])) as img:
            require(img.size==(S,S),'Changed reference depth footprint')
            _,_,normal,regions=depth.depth_reference(np.asarray(img),pose,k)
        rows[str(i)]=assess(raw,valid,normal,regions,k,pose)
        if i in FIT[::22]:
            reference=normal@pose[:,:3].T
            qualified=np.isfinite(reference).all(-1)
            lookup=dict(path=str(root/'rgb/sphere'/f'{i}.png'),identity=record['rgb'])
            panels=[stable.rgb_image(lookup)]
            for vectors,keep in ((-raw,valid),(reference,qualified)):
                display=np.where(keep[...,None],.5*np.nan_to_num(vectors)+.5,0)
                panels.append(Image.fromarray(np.round(255*np.clip(display,0,1)).astype(np.uint8),'RGB'))
            examples[i]=panels

    from PIL import ImageDraw
    sheet=Image.new('RGB',(720,214*len(examples)),'white')
    draw=ImageDraw.Draw(sheet)
    for j,(camera,panels) in enumerate(examples.items()):
        for x,(panel,label) in enumerate(zip(panels,('RGB','StableNormal','Depth normal, offline'))):
            thumb=panel.resize((186,186),Image.Resampling.LANCZOS)
            sheet.paste(thumb,(x*240,j*214+20))
            draw.text((x*240+2,j*214+2),f'{camera}  {label}',fill='black')
    sheet.save(root/'prior-examples.webp',quality=94)
    passed,summary=decision(rows)
    seal=root/'prior-admission.json'
    g.write(seal,dict(p.identity(args),policy=GATE,passed=passed,cameras=rows,summary=summary,
                      predictions=g.item(folder/'receipt.json'),figure=g.item(root/'prior-examples.webp')))
    if not passed:
        return
    dest=root/'orientation'
    dest.mkdir()
    target=np.lib.format.open_memmap(dest/'targets.npy',mode='w+',dtype=np.float32,shape=(len(FIT),S*S,4))
    for j,i in enumerate(FIT):
        raw,valid=checked_normal(folder,r['records'][str(i)])
        target[j,:,:3]=raw.reshape(-1,3)
        target[j,:,3]=valid.ravel()
    target.flush()
    del target
    require(sum(path.stat().st_size for path in folder.iterdir())+(dest/'targets.npy').stat().st_size
            <=p.MAX_PREDICTION_BYTES,'Prediction and target storage ceiling')
    g.write(dest/'targets.json',dict(identity=p.identity(args),admitted=True,cameras=list(map(str,FIT)),
            raster=[S,S],file=g.item(dest/'targets.npy'),gate=g.item(seal)))
