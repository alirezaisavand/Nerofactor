"""Project the recovered triangle boundary and check the delivered depth samples in 3D."""
import json
from pathlib import Path
import numpy as np
from PIL import Image

from benchmarks.sphere_pair import SIZE, calibration, SOURCE, digest, check

DOC = Path(__file__).resolve().parents[1]/'docs/results/anisotropic_geometry/phase1'


def evaluated():
    meta=json.loads((DOC/'scene.json').read_bytes())['external_mesh']
    path=Path(meta['path'])
    check(digest(path)==meta['sha256'],'Unrecognized evaluated geometry')
    with np.load(path,allow_pickle=False) as mesh:
        return mesh['vertices'],mesh['faces']


def contour(x,f,p,k,offset=.5):
    """Scanline winding of projected visible-facing triangles. Cancel interior edges first."""
    q=(x@p[:,:3].T+p[:,3])@k.T
    check(q[:,2].min()>0,'Vertex behind camera')
    uv=q[:,:2]/q[:,2:]-offset
    a,b,c=uv[f].transpose(1,0,2)
    front=(b[:,0]-a[:,0])*(c[:,1]-a[:,1]) < (b[:,1]-a[:,1])*(c[:,0]-a[:,0])
    edges=f[front][:,[0,1,1,2,2,0]].reshape(-1,2)
    _,ind,count=np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
    lines=uv[edges[ind[count==1]]]
    diffs=np.zeros((SIZE,SIZE),dtype=np.int16)
    for (x0,y0),(x1,y1) in lines:
        ys=np.arange(int(np.ceil(min(y0,y1))),int(np.ceil(max(y0,y1))))
        if len(ys):
            xs=np.ceil(x0+(ys-y0)*(x1-x0)/(y1-y0)).astype(int)
            diffs[ys,xs]+=1 if y1>y0 else -1
    winding=diffs.cumsum(axis=1)
    check(not winding[:,-1].any(),'Open contour')
    return winding!=0


def mismatch(hit,label):
    return [int((hit&label).sum()),int((hit&~label).sum()),int((~hit&label).sum())]


def summary(a):
    return dict(samples=int(len(a)),rms=float(np.sqrt(np.mean(a.astype(float)**2))),
                median_p95_p99_max=np.percentile(a,[50,95,99,100]).tolist())


def run():
    import open3d as o
    x,f=evaluated()
    db=o.t.geometry.RaycastingScene(nthreads=4)
    db.add_triangles(x.astype('f4'),f.astype('uint32'))
    paths=SOURCE.parent
    values={k:[] for k in ('half_axial','integer_axial','half_range','half_unscaled')}
    meta=[]
    for i,p,k in calibration():
        depth=np.array(Image.open(paths/f'depth/Image{i:04}.png'))
        mask=np.array(Image.open(paths/f'masks_train/{i:04}.png').convert('L'))>127
        valid=depth<65535
        with Image.open(paths/f'train/{i:04}.png') as image:
            text=image.text
            check(image.size==(SIZE,SIZE) and int(text['Frame'])==i,'Frame association')
        row=dict(id=i,rgb_samples=text.get('cycles.ViewLayer.samples'),rgb_camera=text.get('Camera'),
                 time=text.get('RenderTime'))
        for h,offset in [('half',.5),('integer',0)]:
            silhouette=contour(x,f,p,k,offset)
            row[h+'_mask']=mismatch(silhouette,mask)
            row[h+'_valid_depth']=mismatch(silhouette,valid)
        # Every 13th row/column inside a fixed radius, common valid interior.
        y,z=np.mgrid[7:SIZE:13,7:SIZE:13]
        use=valid[y,z]&mask[y,z]&((z-540)**2+(y-540)**2<305**2)
        y,z=y[use],z[use]
        row['points']=int(len(z))
        for key,errors in values.items():
            plus=0 if key=='integer_axial' else .5
            xyz=np.column_stack(((z+plus-k[0,2])/k[0,0],(y+plus-k[1,2])/k[1,1],np.ones(len(z))))
            if key=='half_range':
                xyz/=np.linalg.norm(xyz,axis=1,keepdims=True)
            scale=15 if key=='half_unscaled' else 7.5
            pts=(xyz*(depth[y,z,None]*(scale/65535))-p[:,3])@p[:,:3]
            errors.append(db.compute_distance(pts.astype('f4'),nthreads=4).numpy())
        meta.append(row)
    perf={}
    for key in ('half_mask','integer_mask','half_valid_depth','integer_valid_depth'):
        stats=np.array([row[key] for row in meta])
        sums=stats.sum(0)
        perf[key]=dict(tp_fp_fn=sums.tolist(),pooled_IoU=sums[0]/sums.sum(),
                       min_IoU=float((stats[:,0]/stats.sum(1)).min()))
    return dict(support=perf,point_to_triangle={k:summary(np.concatenate(v)) for k,v in values.items()},
                open3d=o.__version__,historical_metadata_and_counts=meta)


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
