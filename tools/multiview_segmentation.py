"""Standalone promptable segmentation with fitting-only RGB and optional camera centers."""
import argparse
from collections import Counter
from pathlib import Path
import json
import math
import sys
import time

import numpy as np
from PIL import Image, ImageFilter


def require(test,message):
    if not test:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text())


def dump(path,value):
    with Path(path).open('x') as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write('\n')


def groups(frames,order='capture',angle_limit=35.,max_frames=16):
    """Deterministic capture blocks or nearest-camera paths with hard reset edges."""
    require(order in ('capture','camera') and 1<=max_frames<=32 and 0<angle_limit<=180,
            'Invalid propagation grouping')
    centers=[x.get('center') for x in frames]
    views=[x.get('view') for x in frames]
    use_axes=all(c is not None for c in views)
    calibrated=use_axes or all(c is not None for c in centers)
    require(order=='capture' or calibrated,'Camera order requires camera centers')
    if calibrated:
        xyz=np.array(views if use_axes else centers,float)
        require(xyz.shape==(len(frames),3) and np.isfinite(xyz).all(),'Invalid camera centers or viewing axes')
        if not use_axes:
            xyz-=np.median(xyz,axis=0)
        length=np.linalg.norm(xyz,axis=1)
        calibrated=bool((length>1e-9).all())
        if calibrated:
            v=xyz/length[:,None]
            angle=np.degrees(np.arccos(np.clip(v@v.T,-1,1)))
        else:
            require(order=='capture','Cannot compute camera proximity about the rig center')
    pending=list(range(len(frames)))
    result=[]
    while pending:
        block=[pending.pop(0)]
        while pending and len(block)<max_frames:
            j=min(pending,key=lambda k:(angle[block[-1],k],k)) if order=='camera' else pending[0]
            if calibrated and angle[block[-1],j]>angle_limit:
                break
            block.append(j);pending.remove(j)
        result.append(block)
    return result


def colmap_centers(images):
    """World centers from the standard COLMAP images.bin or two-line images.txt."""
    images=Path(images)
    if images.suffix=='.bin':
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from colmap.read_write_model import read_images_binary
        rows=[(x.name,x.qvec,x.tvec) for x in read_images_binary(str(images)).values()]
    else:
        lines=images.read_text().splitlines()
        rows=[]
        i=0
        while i<len(lines):
            line=lines[i].strip();i+=1
            if not line or line.startswith('#'):
                continue
            a=line.split(maxsplit=9)
            require(len(a)==10 and i<len(lines),'Malformed COLMAP pose row')
            rows.append((a[9],np.asarray(a[1:5],float),np.asarray(a[5:8],float)))
            i+=1
    result={}
    for name,q,t in rows:
        require(abs(np.linalg.norm(q)-1)<1e-4 and name not in result,'Invalid COLMAP camera rotation or name')
        w,x,y,z=q
        R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                    [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                    [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
        result[name]=(-R.T@t).tolist()
    return result


def prompt_pixels(p,shape):
    """Normalized prompts are portable between a photo and derived previews."""
    h,w=shape
    require(p.get('provenance') in ('image-only','user-mask','targeted-image-correction')
            and set(p)<= {'provenance','box','points','labels','mask'},'Unknown or unqualified prompt')
    box=np.asarray(p['box'],np.float32) if 'box' in p else None
    points=np.asarray(p.get('points',[]),np.float32).reshape(-1,2)
    labels=np.asarray(p.get('labels',[]),np.int32)
    require((box is not None or len(points) or p.get('mask')) and
            (box is None or (box.shape==(4,) and np.isfinite(box).all() and ((box>=0)&(box<=1)).all()
            and (box[2:]>box[:2]).all())) and points.shape[0]==len(labels)
            and np.isfinite(points).all() and ((points>=0)&(points<=1)).all()
            and np.isin(labels,[0,1]).all(),'Malformed normalized prompt')
    return dict(box=box*[w-1,h-1,w-1,h-1] if box is not None else None,
                points=points*[w-1,h-1] if len(points) else None,labels=labels if len(labels) else None)


def iou(a,b):
    joined=int((a|b).sum())
    return int((a&b).sum())/joined if joined else 1.


def boundary(mask):
    m=np.pad(mask,1)
    interior=m[:-2,1:-1]&m[2:,1:-1]&m[1:-1,:-2]&m[1:-1,2:]
    return mask&~interior


def score(pred,truth):
    from scipy.ndimage import distance_transform_edt
    require(pred.shape==truth.shape,'Compared mask coordinates differ')
    both=int((pred&truth).sum())
    a,b=boundary(pred),boundary(truth)
    tolerance=max(1.,.003*np.hypot(*pred.shape))
    p=float(np.mean(distance_transform_edt(~b)[a]<=tolerance)) if a.any() and b.any() else 0.
    r=float(np.mean(distance_transform_edt(~a)[b]<=tolerance)) if a.any() and b.any() else 0.
    return dict(IoU=iou(pred,truth),precision=both/max(int(pred.sum()),1),recall=both/max(int(truth.sum()),1),
                boundary_F=2*p*r/(p+r) if p+r else 0.,boundary_tolerance_px=tolerance,
                false_foreground=int((pred&~truth).sum()),missing_foreground=int((truth&~pred).sum()))


def combine(independent,forward,reverse,trimap=False):
    """Logit sign majority; report disagreement separately from confidence."""
    votes=np.stack([x>0 for x in (independent,forward,reverse)])
    fused=(votes.sum(0)>=2)
    consensus_mask=((forward.astype(np.float32)+reverse.astype(np.float32))/2)>0
    area=float(fused.mean())
    diagnostics=dict(area_fraction=area,forward_reverse_IoU=iou(votes[1],votes[2]),
                     independent_video_IoU=iou(votes[0],consensus_mask),
                     reasons=[])
    for flag,name in ((not .01<=area<=.95,'extreme_area'),
                      (diagnostics['forward_reverse_IoU']<.85,'directional_drift'),
                      (diagnostics['independent_video_IoU']<.85,'image_video_disagreement')):
        if flag:diagnostics['reasons'].append(name)
    if not trimap:
        return consensus_mask,fused,diagnostics,None
    margin=max(1,math.ceil(.005*min(fused.shape)))
    def filter_mask(mask,kind,edge):
        padded=np.pad(mask,margin,constant_values=edge)
        filtered=Image.fromarray(padded.astype(np.uint8)).filter(kind(2*margin+1))
        return np.asarray(filtered)[margin:-margin,margin:-margin]==1
    foreground=filter_mask(votes.all(0),ImageFilter.MinFilter,False)
    background=~filter_mask(votes.any(0),ImageFilter.MaxFilter,True)
    trimap_out=np.full(fused.shape,128,np.uint8)
    trimap_out[foreground]=255
    trimap_out[background]=0
    return consensus_mask,fused,diagnostics,trimap_out


def overlay(rgb,mask):
    out=rgb.copy()
    out[mask]=np.round(rgb[mask]*.75+np.array([22,220,218])*.25).astype(np.uint8)
    out[boundary(mask)]=[18,255,251]
    return Image.fromarray(out)


def read_mask(path):
    with Image.open(path) as im:
        x=np.asarray(im)
    require(x.ndim==2 and np.isin(x,[0,255]).all(),'Expected a binary 0/255 grayscale PNG')
    return x==255


def validate_frames(frames,root):
    ids=set()
    rasters=set()
    require(frames,'No fitting frames')
    for f in frames:
        require(set(f)<= {'id','file','center','view'} and f['id'] not in ids and Path(f['file']).name==f['file']
                and Path(f['id']).name==f['id'] and f['id'] not in ('','.','..')
                and (root/f['file']).is_file() and not (root/f['file']).is_symlink(),'Invalid fitting frame')
        ids.add(f['id'])
        rasters.add(f['file'])
    require(len(ids)==len(rasters),'Duplicate RGB frames')


def run_case(spec,root,prompts,output,model,counter):
    """Backend injection keeps CPU tests free of any model construction."""
    frames=spec['frames']
    validate_frames(frames,root)
    require(set(spec)<= {'frames','groups','trimap','corrections'},'Foreign fields in model case specification')
    all_ids={f['id'] for f in frames}
    require(set(prompts)<=all_ids,'Prompt targets an unavailable fitting image')
    output.mkdir()
    summary={};used=set()
    for j,block in enumerate(spec['groups']):
        require(block and all(type(i) is int and 0<=i<len(frames) and i not in used for i in block)
                and len(set(block))==len(block),'Invalid propagation sequence')
        used.update(block)
        path=output/f'input-block-{j}'
        path.mkdir()
        rgb=[]
        local_prompts={}
        for k,idx in enumerate(block):
            f=frames[idx]
            with Image.open(root/f['file']) as im:
                x=im.convert('RGB')
                rgb.append(np.asarray(x))
                target=path/f'{k:05d}.jpg'
            if im.format=='JPEG':
                from shutil import copyfile
                copyfile(root/f['file'],target)
            else:
                x.save(target,quality=100,subsampling=0)
            if f['id'] in prompts:
                local_prompts[k]=prompts[f['id']]
        require(len({x.shape for x in rgb})==1,'Use separate propagation blocks for different raster sizes')
        require(0 in local_prompts and len(block)-1 in local_prompts,'Each block needs RGB-only prompts at both ends')
        shape=rgb[0].shape[:2]
        # Use the exact same frame bytes in the two model modes.
        rgb=[np.asarray(Image.open(path/f'{k:05d}.jpg').convert('RGB')) for k in range(len(block))]
        start=time.monotonic()
        fw=model.video(path,local_prompts,shape,len(block),False,counter)
        bw=model.video(path,local_prompts,shape,len(block),True,counter) if len(block)>1 else fw
        counter.seconds['video']+=time.monotonic()-start
        require(set(fw)==set(bw)==set(range(len(block))),'Incomplete forward or backward coverage')
        previous=None
        for k,idx in enumerate(block):
            f=frames[idx];name=f['id']
            nearest=min(local_prompts,key=lambda n:(abs(n-k),n))
            if k in local_prompts:
                prompt=local_prompts[k]
            else:
                require('box' in local_prompts[nearest],'Unprompted independent comparison needs a nearby anchor box')
                prompt=dict(box=local_prompts[nearest]['box'],provenance='image-only')
            correction=spec.get('corrections',{}).get(name)
            start=time.monotonic()
            logits=model.image(rgb[k],prompt,counter)
            counter.seconds['image']+=time.monotonic()-start
            require(all(x.shape==shape and np.isfinite(x).all() for x in (logits,fw[k],bw[k])),'Invalid SAM output')
            prop,fused,d,trimap=combine(logits,fw[k],bw[k],spec.get('trimap',True))
            frame_dir=output/name
            frame_dir.mkdir()
            np.savez_compressed(frame_dir/'scores.npz',independent=logits.astype(np.float32),
                                forward=fw[k].astype(np.float32),reverse=bw[k].astype(np.float32))
            masks=dict(independent=logits>0,propagated=prop,consensus=fused)
            if correction is not None:
                amended=model.image(rgb[k],correction,counter)
                require(amended.shape==shape and np.isfinite(amended).all(),'Invalid targeted correction')
                masks['corrected']=amended>0
            for method,mask in masks.items():
                Image.fromarray(mask.astype(np.uint8)*255).save(frame_dir/f'{method}.png')
                overlay(rgb[k],mask).save(frame_dir/f'{method}-overlay.jpg',quality=88)
            if trimap is not None:
                Image.fromarray(trimap).save(frame_dir/'trimap.png')
                d['trimap_unknown_fraction']=float((trimap==128).mean())
            if previous is not None and abs(d['area_fraction']-previous)>.15:
                d['reasons'].append('adjacent_area_change')
            previous=d['area_fraction']
            d.update(block=j,prompted=k in local_prompts,box_source=frames[block[nearest]]['id'],
                     corrected=correction is not None)
            summary[name]=d
    require(used==set(range(len(frames))),'Missing fitting frames in propagation')
    dump(output/'receipt.json',dict(views=summary,prompted=len(prompts),
         corrected=sum(x['corrected'] for x in summary.values()),work=dict(counter.counts),
         timing_cumulative=dict(counter.seconds)))
    return summary


class Budget:
    def __init__(self,caps):
        self.caps=caps
        self.counts=Counter()
        self.seconds=Counter()

    def add(self,key,n=1):
        require(n>=0 and key in self.caps and self.counts[key]+n<=self.caps[key],'Segmentation cap: '+key)
        self.counts[key]+=n


class SAM21:
    def __init__(self,checkpoint,device,counter,video=True):
        import torch
        from sam2.build_sam import build_sam2, build_sam2_video_predictor
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.torch=torch
        self.target=device
        config='configs/sam2.1/sam2.1_hiera_l.yaml'
        counter.add('model_loads')
        net=build_sam2(config,str(checkpoint),device=device,apply_postprocessing=False)
        self.predictor=SAM2ImagePredictor(net)
        if video:
            counter.add('model_loads')
            self.video_predictor=build_sam2_video_predictor(config,str(checkpoint),device=device,
                                      apply_postprocessing=False,vos_optimized=False)

    def mask(self,p,shape):
        m=read_mask(Path(p['mask']))
        require(m.shape==shape,'Prompt mask dimensions differ')
        return m

    def image(self,rgb,p,counter):
        counter.add('image_predictions')
        x=prompt_pixels(p,rgb.shape[:2])
        with self.torch.inference_mode():
            self.predictor.set_image(rgb)
            mask_input=None
            if p.get('mask'):
                m=Image.fromarray(self.mask(p,rgb.shape[:2]).astype(np.uint8))
                low=np.asarray(m.resize((256,256),Image.Resampling.NEAREST),dtype=np.float32)
                mask_input=(low[None]*2-1)*8
            masks,_,_=self.predictor.predict(point_coords=x['points'],point_labels=x['labels'],box=x['box'],
                     mask_input=mask_input,multimask_output=False,return_logits=True,normalize_coords=True)
        return masks[0]

    def video(self,path,prompts,shape,count,reverse,counter):
        counter.add('video_states')
        # init_state loads the block and encodes the first image. Other backbone
        # fetches are bounded by the prompt and traversal caps below.
        counter.add('video_input_frames',count)
        v=self.video_predictor
        with self.torch.inference_mode():
            state=v.init_state(str(path),offload_video_to_cpu=True,offload_state_to_cpu=True)
            for k,p in sorted(prompts.items()):
                counter.add('video_prompt_calls')
                if p.get('mask'):
                    require(not p.get('points'),'Choose a mask or point prompts per video keyframe')
                    v.add_new_mask(state,k,1,self.mask(p,shape))
                else:
                    x=prompt_pixels(p,shape)
                    v.add_new_points_or_box(state,k,1,points=x['points'],labels=x['labels'],box=x['box'])
            counter.add('video_frame_returns',count)
            returned={}
            begin=count-1 if reverse else 0
            for k,ids,logits in v.propagate_in_video(state,start_frame_idx=begin,
                                                    max_frame_num_to_track=count-1,reverse=reverse):
                require(ids==[1] and k not in returned,'Unexpected video object or duplicate frame')
                returned[k]=logits[0,0].float().cpu().numpy()
        return returned


def main():
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest='mode',required=True)
    planning=modes.add_parser('plan')
    planning.add_argument('input_manifest',type=Path)
    planning.add_argument('output',type=Path)
    planning.add_argument('--order',choices=('capture','camera'),default='capture')
    planning.add_argument('--colmap-images',type=Path)
    planning.add_argument('--angle',type=float,default=35.)
    planning.add_argument('--group-size',type=int,default=16)
    inference=modes.add_parser('infer')
    for name in ('case','rgb','prompts','checkpoint','output'):
        inference.add_argument(name,type=Path)
    inference.add_argument('--device',default='cuda:0')
    inference.add_argument('--method',choices=('independent','paired'),default='paired')
    args=p.parse_args()
    if args.mode=='plan':
        frames=load(args.input_manifest)['frames']
        if args.colmap_images:
            cameras=colmap_centers(args.colmap_images)
            frames=[dict(f,center=cameras[f['file']]) for f in frames]
        dump(args.output,dict(frames=frames,groups=groups(frames,args.order,args.angle,args.group_size),trimap=True))
    else:
        case=load(args.case)
        n=len(case['frames']);b=len(case['groups'])
        counter=Budget(dict(model_loads=2,image_predictions=2*n,video_states=2*b,
             video_input_frames=2*n,video_prompt_calls=2*n,video_frame_returns=2*n))
        started=time.monotonic()
        paired=args.method=='paired'
        prompts=load(args.prompts)
        if not paired:
            validate_frames(case['frames'],args.rgb)
            require(set(prompts)=={x['id'] for x in case['frames']},'Provide one prompt per independent frame')
        model=SAM21(args.checkpoint,args.device,counter,video=paired)
        if paired:
            run_case(case,args.rgb,prompts,args.output,model,counter)
        else:
            args.output.mkdir()
            for f in case['frames']:
                with Image.open(args.rgb/f['file']) as im:
                    rgb=np.array(im.convert('RGB'))
                logits=model.image(rgb,prompts[f['id']],counter)
                require(logits.shape==rgb.shape[:2] and np.isfinite(logits).all(),'Invalid SAM still prediction')
                name=f['id']
                np.save(args.output/f'{name}-logits.npy',logits.astype(np.float32),allow_pickle=False)
                mask=logits>0
                Image.fromarray(mask.astype(np.uint8)*255).save(args.output/f'{name}.png')
                overlay(rgb,mask).save(args.output/f'{name}-overlay.jpg')
        dump(args.output/'run.json',dict(seconds=time.monotonic()-started,work=dict(counter.counts)))


if __name__=='__main__':
    main()
