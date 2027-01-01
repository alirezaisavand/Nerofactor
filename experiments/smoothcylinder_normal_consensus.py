"""CPU reconstruction of leave-one-view-out normal targets, without reference data."""
import argparse
from pathlib import Path
import resource
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from benchmarks import bell_nero_gate29 as g, sphere_pair as pair
from benchmarks.bell_geometry_e11 import mesh_arrays
from experiments import stablenormal_gate36 as normals
from infrastructure.signatures import require

ROOT=g.ROOT
FREEZE='docs/protocols/SMOOTHCYLINDER_NORMAL_CONSENSUS_V1.freeze.json'
PROTOCOL='smoothcylinder-normal-consensus-v1'
OUTPUT=Path('/home/isavand/paper/evidence/smoothcylinder-normal-consensus-v1-db7b56e04e214f0e88ac0918b37917a2')
FITTING=tuple(map(str,pair.FIT))
POLICY=dict(stride=8,lattice_offset=4,visibility_abs=.001,donor_facing=.20,receiver_facing=.20,
            cutoff_degrees=30.,iterations=4,min_inliers=6,min_inlier_fraction=.60,
            min_view_spread_degrees=10.,max_donor_casts=40_000_000,cpus=4,seconds=1800,
            max_target_bytes=512*1024**2)
LATTICE=(np.arange(POLICY['lattice_offset'],pair.SIZE,POLICY['stride'])[:,None]*pair.SIZE
         + np.arange(POLICY['lattice_offset'],pair.SIZE,POLICY['stride']))
CONSTRUCTION='construction.json'


def settings(path,digest):
    f=g.read(path)
    require(g.digest(path)==digest and f['protocol']==PROTOCOL and f['construction']==POLICY
            and f['output']==str(OUTPUT),'Detached consensus freeze')
    for name,item in f['sources'].items():
        g.check(ROOT/name,item)
    return f


def file(info):
    return g.check(Path(info['path']),info['identity'])


def read_normal(folder,record):
    with np.load(g.check(folder/record['path'],record['identity']),allow_pickle=False) as z:
        raw,valid=z['normal_model'],z['valid']
    require(raw.shape==(pair.SIZE,pair.SIZE,3) and raw.dtype==np.float32
            and valid.shape==raw.shape[:2] and valid.dtype==np.bool_
            and int(valid.sum())==record['valid'] and np.isfinite(raw).all()
            and (raw[~valid]==0).all(),'Detached original prediction')
    return raw,valid


def normalized(x):
    length=np.linalg.norm(x,axis=-1,keepdims=True)
    return x/np.maximum(length,1e-12)


def fuse(vectors,view_dirs,keep,receiver_dir):
    """Redescending spherical M estimate. Donor and receiver directions point toward cameras."""
    count=keep.sum(1)
    axis=normalized((vectors*keep[...,None]).sum(1))
    cutoff=np.cos(np.deg2rad(POLICY['cutoff_degrees']))
    for _ in range(POLICY['iterations']):
        dot=np.sum(vectors*axis[:,None],axis=-1)
        weights=np.clip((dot-cutoff)/(1-cutoff),0,1)**2*keep
        axis=normalized((vectors*weights[...,None]).sum(1))
    dot=np.sum(vectors*axis[:,None],axis=-1)
    inlier=(dot>=cutoff)&keep
    n=inlier.sum(1)
    ratio=n/np.maximum(count,1)
    # Chordal RMS angular spread of the supporting directions about their mean.
    view_mean=(view_dirs*inlier[...,None]).sum(1)/np.maximum(n,1)[:,None]
    spread=np.rad2deg(np.sqrt(2*np.maximum(0.,1-np.linalg.norm(view_mean,axis=1))))
    agreement=(dot*inlier).sum(1)/np.maximum(n,1)
    confidence=(ratio*np.clip(n/16,0,1)*np.clip(spread/25.,0,1)
                *np.clip((agreement-cutoff)/(1-cutoff),0,1))
    valid=((n>=POLICY['min_inliers']) & (ratio>=POLICY['min_inlier_fraction'])
           & (spread>=POLICY['min_view_spread_degrees'])
           & (np.sum(axis*receiver_dir,axis=1)>=POLICY['receiver_facing']))
    return axis,valid,count,n,spread,confidence


def projection(points,pose,K):
    xy,positive=normals.project(points,pose,K)
    inside=positive & (xy>=.5).all(-1) & (xy<pair.SIZE-.5).all(-1)
    return xy,inside


def construct(inputs,out,identity):
    """Accept only the RGB prediction receipt, fit calibration and proxy triangle geometry."""
    import open3d as o3d
    start=time.monotonic()
    report=g.read(file(inputs['predictions_receipt']))
    require(report['identity']==inputs['prediction_execution'] and report['calls']==len(FITTING)
            and set(report['records'])==set(FITTING),'Detached prediction provenance')
    cams=g.read(file(inputs['calibration']))
    require(set(FITTING)<=set(cams),'Missing fitting camera')
    poses={c:tuple(map(np.asarray,cams[c])) for c in FITTING}
    centers={c:-pose[:,:3].T@pose[:,3] for c,(pose,_) in poses.items()}
    raw_fields={}
    for c in FITTING:
        raw,valid=read_normal(Path(inputs['prediction_folder']),report['records'][c])
        require(report['records'][c]['seed']==6033+int(c),'Detached prediction seed')
        raw_fields[c]=normals.model_to_world(raw,poses[c][0])[0],valid
    v,t=mesh_arrays(file(inputs['proxy_mesh']))
    db=o3d.t.geometry.RaycastingScene(nthreads=POLICY['cpus'])
    db.add_triangles(v.astype(np.float32,copy=False),t.astype(np.uint32))
    files={}
    counts=dict(primary=0,proxy_hits=0,donor_casts=0,visible=0,valid_donors=0,accepted=0)
    written=0
    pixels=LATTICE.ravel()

    def cast(origin,direction):
        rays=np.column_stack((np.broadcast_to(origin,direction.shape),direction)).astype(np.float32)
        return db.cast_rays(o3d.core.Tensor(rays),nthreads=POLICY['cpus'])['t_hit'].numpy()

    for receiving in FITTING:
        origin,directions=pair.primary(*poses[receiving],pixels)
        distance=cast(origin,directions)
        hits=np.flatnonzero(np.isfinite(distance)&(distance>0))
        world=origin+directions[hits]*distance[hits,None]
        counts['primary']+=len(pixels)
        counts['proxy_hits']+=len(hits)
        vectors=np.zeros((len(hits),len(FITTING),3),np.float32)
        views=np.zeros_like(vectors)
        keep=np.zeros(vectors.shape[:2],bool)
        # No receiving-view prediction enters this branch or the estimator.
        for j,donor in enumerate(FITTING):
            if donor==receiving:
                continue
            xy,inside=projection(world,*poses[donor])
            ids=np.flatnonzero(inside)
            if not len(ids):
                continue
            diff=world[ids]-centers[donor]
            length=np.linalg.norm(diff,axis=1)
            forward=diff/length[:,None]
            counts['donor_casts']+=len(ids)
            require(counts['donor_casts']<=POLICY['max_donor_casts'],'Donor raycast ceiling exceeded')
            seen=abs(cast(centers[donor],forward)-length)<=POLICY['visibility_abs']
            counts['visible']+=int(seen.sum())
            ids=ids[seen]
            candidates,usable=normals.bilinear(*raw_fields[donor],xy[ids])
            toward=-forward[seen]
            usable &= (candidates*toward).sum(-1)>=POLICY['donor_facing']
            counts['valid_donors']+=int(usable.sum())
            vectors[ids,j]=candidates
            views[ids,j]=toward
            keep[ids,j]=usable
        axis,valid,donors,inliers,spread,confidence=fuse(vectors,views,keep,-directions[hits])
        consensus=dict(i=hits,pixels=pixels[hits],normal=axis.astype(np.float32),valid=valid,
                       donors=donors.astype(np.uint8),inliers=inliers.astype(np.uint8),
                       spread=spread.astype(np.float32),confidence=confidence.astype(np.float32))
        counts['accepted']+=int(valid.sum())
        path=out/f'view-{receiving}.npz'
        with path.open('xb') as stream:
            np.savez_compressed(stream,**consensus)
        files[receiving]=g.item(path)
        written+=files[receiving]['bytes']
        require(written<=POLICY['max_target_bytes']
                and time.monotonic()-start<POLICY['seconds'],'Construction resource ceiling')
    require(counts['primary']==len(FITTING)*LATTICE.size,'Incomplete receiver lattice')
    g.write(out/CONSTRUCTION,dict(identity,inputs=inputs,files=files,counts=counts,
                 seconds=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))


def main():
    import os
    from importlib.metadata import version
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('construct','score'))
    parser.add_argument('--commit',required=True)
    parser.add_argument('--freeze-sha256',required=True)
    args=parser.parse_args()
    f=settings(ROOT/FREEZE,args.freeze_sha256)
    require(subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==args.commit
            and not subprocess.check_output(['git','status','--porcelain']),
            'Expected the exact clean CPU execution commit')
    require(len(os.sched_getaffinity(0))==POLICY['cpus'] and os.environ.get('CUDA_VISIBLE_DEVICES')==''
            and {n:version(n) for n in f['runtime']}==f['runtime'],'Wrong isolated CPU environment')
    identity=dict(protocol=PROTOCOL,commit=args.commit,freeze_sha256=args.freeze_sha256)
    if args.phase=='construct':
        OUTPUT.mkdir(exist_ok=False)
        construct(f['inputs'],OUTPUT,identity)
    else:
        from experiments import score_smoothcylinder_normal_consensus as score
        score.run(f,OUTPUT,identity)


if __name__=='__main__':
    main()
