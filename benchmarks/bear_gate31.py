"""Bear evaluation and geometry-derived material input conventions."""
import numpy as np

from infrastructure.signatures import require

# All distances are in the archived normalized acquisition frame.
F_TOLERANCES=(.005,.01,.02)


def srgb_decode(rgb):
    """Interpret the delivered JPEG codes as SDR sRGB."""
    rgb=np.asarray(rgb)
    require(rgb.dtype==np.uint8 and rgb.shape[-1]==3,'Expected original uint8 RGB')
    x=rgb.astype(np.float32)/255
    return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)


def receiving_rays(rgb,position,raw_normal,direction,depth):
    """Construct fitting rows only from the native reconstruction and observed RGB."""
    linear=srgb_decode(rgb).reshape(-1,3)
    depth=np.asarray(depth).ravel()
    require(position.shape==raw_normal.shape==direction.shape==linear.shape and len(depth)==len(linear)
            and np.isfinite(depth).all() and (depth>=0).all(),'Unexpected traced Bear raster')
    hit=depth<10
    ids=np.flatnonzero(hit)
    n=-raw_normal[ids].astype(np.float32)
    length=np.linalg.norm(n,axis=1,keepdims=True)
    require(np.isfinite(position[ids]).all() and np.isfinite(n).all() and (length>0).all(),
            'Undefined native foreground geometry')
    n/=length
    wo=-direction[ids].astype(np.float32)
    require(np.isfinite(wo).all() and (abs(np.linalg.norm(wo,axis=1)-1)<=2e-6).all(),
            'Outgoing rays are not unit length')
    facing=(n*wo).sum(1)>0
    return dict(pixel_indices=ids,position=position[ids].astype(np.float32),normals=n,outgoing=wo,
                shader_valid=facing,linear_rgb=linear[ids],full_linear_rgb=linear,hit_mask=hit)


def area_samples(vertices,faces,n=250000,seed=6033):
    """Deterministic area sampling of each immutable comparison mesh."""
    a,b,c=(vertices[faces[:,j]].astype(float) for j in range(3))
    face_area=np.linalg.norm(np.cross(b-a,c-a),axis=1)/2
    require(np.isfinite(face_area).all() and (face_area>0).all() and n>0,'Invalid metric surface')
    rng=np.random.default_rng(seed)
    ids=rng.choice(len(faces),n,p=face_area/face_area.sum())
    u,v=rng.random((2,n))
    r=np.sqrt(u)
    return a[ids]*(1-r[:,None])+b[ids]*(r*(1-v))[:,None]+c[ids]*(r*v)[:,None]


def surface_scores(candidate_to_reference,reference_to_candidate):
    a,b=(np.asarray(x,dtype=float) for x in (candidate_to_reference,reference_to_candidate))
    require(all(x.ndim==1 and len(x)>0 and np.isfinite(x).all() and (x>=0).all() for x in (a,b)),
            'Distances must include all eligible surface samples')
    def tail(x):
        return dict(count=len(x),mean=float(x.mean()),median=float(np.median(x)),
                    p95=float(np.quantile(x,.95)),p99=float(np.quantile(x,.99)))
    thresholds=[]
    for t in F_TOLERANCES:
        p=float(np.mean(a<=t));r=float(np.mean(b<=t))
        thresholds.append(dict(tolerance=t,precision=p,recall=r,F=2*p*r/(p+r) if p+r else 0.))
    return dict(accuracy=tail(a),completeness=tail(b),symmetric_mean_L1=float((a.mean()+b.mean())/2),thresholds=thresholds)


def pixel_scores(predicted,observed,use):
    """Unit-range sRGB scores on an explicitly shared mask."""
    p,t=(np.asarray(x,dtype=np.float64).reshape(-1,3) for x in (predicted,observed))
    require(p.shape==t.shape and use.shape==(len(p),) and use.dtype==bool and np.isfinite(p).all()
            and np.isfinite(t).all(),'Invalid held-image statistic inputs')
    err=float(np.square(p[use]-t[use]).sum())
    scalars=int(use.sum())*3
    return dict(points=int(use.sum()),scalars=scalars,residual_sum_squared=err,
                PSNR_sRGB_unit=float(-10*np.log10(err/scalars)) if scalars and err else None,
                perfect=bool(scalars and not err))
