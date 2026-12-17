"""File-only registration of historical depth to archived Smoothcylinder cameras."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize_scalar

from benchmarks import sphere_pair as pair

ROOT = Path('/home/isavand/paper/data/nerf_synthetic/smoothcylinder')
SIZE = pair.SIZE
FIT_PROBES = pair.FIT[::7]


def identity(path):
    with path.open('rb') as stream:
        return dict(bytes=path.stat().st_size, sha256=hashlib.file_digest(stream, 'sha256').hexdigest())


def load(root):
    cameras = json.loads((root/'transforms_train.json').read_text())
    focal = SIZE / (2*np.tan(cameras['camera_angle_x']/2))
    assert len(cameras['frames']) == len(pair.ALL)
    inventory = {'transforms_train.json':identity(root/'transforms_train.json')}
    views = {}
    for i, frame in zip(pair.ALL,cameras['frames']):
        names = f'train/{i:04}.png',f'depth/Image{i:04}.png',f'masks_train_binary/{i:04}.png'
        assert frame['file_path'].replace(chr(92),'/') == names[0]
        for name in names:
            inventory[name] = identity(root/name)
        with Image.open(root/names[0]) as rgb, Image.open(root/names[1]) as d, Image.open(root/names[2]) as m:
            assert rgb.mode == 'RGBA' and rgb.getchannel('A').getextrema() == (255,255)
            assert rgb.size == d.size == m.size == (SIZE,SIZE) and d.mode == 'I;16' and m.mode == 'L'
            depth = np.asarray(d)
            mask = np.asarray(m) > 0
            assert set(np.unique(m)) == {0,255}
            support = depth < 65535
            assert support.any() and depth[support].min() > 0
            timestamps = {k:rgb.info.get(k) for k in ('File','Date','Frame','Camera')}
        mat = np.asarray(frame['transform_matrix'])
        rot = np.diag([1.,-1.,-1.])@mat[:3,:3].T
        assert np.max(abs(rot@rot.T-np.eye(3))) < 2e-6 and abs(np.linalg.det(rot)-1) < 2e-6
        origin = mat[:3,3]/2
        # Sample only a fixed interior lattice. Preserve raw depth and full mask
        # counts for independent cross-view checks.
        core = distance_transform_edt(support & mask) >= 5
        y,x = np.nonzero(core[4::13,4::13])
        y,x = y*13+4,x*13+4
        rays = np.stack(((x+.5-SIZE/2)/focal,(y+.5-SIZE/2)/focal,np.ones(len(x))),axis=-1)
        views[i] = dict(r=rot,o=origin,d=depth,core=core,rays=rays,codes=depth[y,x]/65535,
                        mask_stats=dict(depth_pixels=int(support.sum()),mask_pixels=int(mask.sum()),
                                        disagreement=int((mask!=support).sum()),
                                        intersection=int((mask&support).sum())),rgb_metadata=timestamps)
    return focal,views,inventory


def compare(focal,views,ids,scale,mode):
    """Calibrated reprojection with quantized depth sampled at projected pixel centers."""
    rows = []
    for i in ids:
        src = views[i]
        # Neighbor selection uses cameras alone, and all counterparts are fitting.
        neighbors = sorted((j for j in pair.FIT if j != i),
                           key=lambda j:(np.linalg.norm(src['o']-views[j]['o']),j))[:4]
        directions = src['rays']
        if mode == 'range':
            directions = directions/np.linalg.norm(directions,axis=1,keepdims=True)
        xyz = (directions*src['codes'][:,None]*scale)@src['r']+src['o']
        for j in neighbors:
            dst = views[j]
            camera = (xyz-dst['o'])@dst['r'].T
            in_front = camera[:,2] > 0
            pixels = np.full((len(camera),2),-1.)
            pixels[in_front] = focal*camera[in_front,:2]/camera[in_front,2:]+SIZE/2-.5
            x,y = np.floor(pixels).astype(int).T
            inside = np.flatnonzero(in_front & (x>=0)&(x+1<SIZE)&(y>=0)&(y+1<SIZE))
            xi,yi=x[inside],y[inside]
            interior=dst['core'][yi,xi]&dst['core'][yi+1,xi]&dst['core'][yi,xi+1]&dst['core'][yi+1,xi+1]
            k=inside[interior]
            dx,dy=(pixels[k]-np.floor(pixels[k])).T
            xk,yk=x[k],y[k]
            d=dst['d']
            value=((1-dx)*(1-dy)*d[yk,xk]+dx*(1-dy)*d[yk,xk+1]+
                   (1-dx)*dy*d[yk+1,xk]+dx*dy*d[yk+1,xk+1])*scale/65535
            expected=(camera[k,2] if mode=='axial' else np.linalg.norm(camera[k],axis=1))
            err=expected-value
            rows.append(dict(i=i,j=j,total=len(camera),hit=len(k),errors=err))
    return rows


def summarize(rows):
    total=sum(r['total'] for r in rows)
    hit=sum(r['hit'] for r in rows)
    e=np.concatenate([r['errors'] for r in rows])
    # Treat substantial positive residuals as occlusions, not as agreement.
    # Report the denominator and both error tails for the entire projection set.
    near=e<=.02
    q=lambda a: ([float(x) for x in np.quantile(a,[.5,.9,.95])] if len(a) else None)
    return dict(projected=total,accepted_interior=hit,nonoccluded=int(near.sum()),
                under_005=int((abs(e)<=.005).sum()),undershoot_02=int((e<-.02).sum()),
                occluded_02=int((e>.02).sum()),abs_median_p90_p95=q(abs(e)),
                nonoccluded_abs_median_p90_p95=q(abs(e[near])),
                by_view={str(i):dict(projected=sum(r['total'] for r in rows if r['i']==i),
                    interior=sum(r['hit'] for r in rows if r['i']==i),
                    within_005=sum(int((abs(r['errors'])<=.005).sum()) for r in rows if r['i']==i))
                    for i in sorted({r['i'] for r in rows})})


def audit(root):
    focal,views,inventory=load(root)
    result={}
    for mode in ('axial','range'):
        def cost(scale):
            rows=compare(focal,views,FIT_PROBES,scale,mode)
            return sum(np.minimum(abs(r['errors']),.03).sum()+.03*(r['total']-r['hit'])
                       for r in rows)/sum(r['total'] for r in rows)
        scales=np.linspace(5,11,25)
        i=int(np.argmin([cost(s) for s in scales]))
        best=minimize_scalar(cost,bounds=(scales[max(0,i-1)],scales[min(len(scales)-1,i+1)]),
                             method='bounded',options={'xatol':.00002})
        scale=float(best.x)
        result[mode]=dict(scale=scale,fit_cost=float(best.fun),
            fit=summarize(compare(focal,views,FIT_PROBES,scale,mode)),
            held=summarize(compare(focal,views,pair.HELD,scale,mode)))
    return dict(root=str(root),focal_pixels=focal,units='archived Blender world / 2',
                fit=list(pair.FIT),fitting_probes=list(FIT_PROBES),validation=list(pair.VAL),held=list(pair.HELD),
                hypotheses=result,files=inventory,views={str(i):dict(v['mask_stats'],rgb_metadata=v['rgb_metadata'])
                                                        for i,v in views.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    result=audit(ROOT)
    with args.output.open('x') as stream:
        json.dump(result,stream,indent=2,sort_keys=True)
        stream.write('\n')
