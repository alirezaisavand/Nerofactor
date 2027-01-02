"""Run one fixed-vertex correction of the V1 proxy integration solve."""
import argparse
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from experiments import run_smoothcylinder_proxy_normals as v1
from infrastructure.signatures import require

g, method, ROOT = v1.g, v1.method, v1.ROOT
PROTOCOL = 'smoothcylinder-proxy-normal-integration-v2'
FREEZE = ROOT/'docs/protocols/SMOOTHCYLINDER_PROXY_NORMAL_INTEGRATION_V2.freeze.json'
OUTPUT = v1.OUTPUT.parent/'smoothcylinder-proxy-normal-integration-v2-4aecc12711a24ca9ab133f1ed60f9e25'
REPLAY = v1.OUTPUT.parent/'smoothcylinder-proxy-normal-v2-v1-replay-39f882ccc0074f40aad3a4fed630655'
CORRECTION = dict(pin_face_altitude_below=.00005, conditioning_vertex_displacement=0., topology_edits=0)


def proposal():
    f = v1.proposal()
    replay = g.read(REPLAY/'replay.json')
    require(replay['inputs']==f['inputs'] and replay['v1_freeze_sha256']==g.digest(v1.FREEZE)
            and replay['steps'][-1]['altitudes'][-1]<CORRECTION['pin_face_altitude_below'],
            'Detached V1 geometry-only replay')
    f.update(protocol=PROTOCOL,output=str(OUTPUT),correction=CORRECTION,
             replay=dict(path=str(REPLAY),identity=g.item(REPLAY/'replay.json')))
    for name in ('experiments/run_smoothcylinder_proxy_normals_v2.py',
                 'docs/protocols/SMOOTHCYLINDER_PROXY_NORMAL_INTEGRATION_V2.md'):
        f['sources'][name] = g.item(ROOT/name)
    return f


def integrate(v, faces, normals, target, confidence, policy, out):
    original = method.crosses(v,faces)
    original_area = np.linalg.norm(original,axis=1)
    tri = v[faces]
    max_edge = np.linalg.norm(tri-np.roll(tri,1,axis=1),axis=-1).max(1)
    altitude = original_area/max_edge
    pinned_faces = altitude<CORRECTION['pin_face_altitude_below']
    pinned = np.unique(faces[pinned_faces])
    free = np.ones(len(v),bool)
    free[pinned] = False
    require(0<len(pinned)<len(v),'Unexpected constrained vertex inventory')
    matrix,rhs,drive = method.assemble(v,faces,normals,target,confidence,policy)
    reduced = matrix[free][:,free].tocsr()
    reduced_rhs = rhs[free]
    inv = 1/reduced.diagonal()
    pre = LinearOperator(reduced.shape,matvec=lambda x:inv*x,dtype=reduced.dtype)
    iterations = []
    solution,info = cg(reduced,reduced_rhs,M=pre,rtol=policy['cg_rtol'],atol=0,maxiter=policy['cg_iterations'],
                       callback=lambda _:iterations.append(None))
    u = np.zeros(len(v))
    u[free] = solution
    displacement = u[:,None]*normals
    residual = np.linalg.norm(reduced@solution-reduced_rhs)/max(np.linalg.norm(reduced_rhs),1e-14)
    scale = min(1.,policy['max_displacement']/max(np.max(np.abs(u)),1e-14))
    steps,ratios,dots = [],[],[]
    valid = False
    if info==0 and np.isfinite(u).all():
        for half in range(policy['trust_halvings']+1):
            q = (v+scale*displacement).astype(np.float32)
            updated = method.crosses(q.astype(np.float64),faces)
            ratio = np.linalg.norm(updated,axis=1)/original_area
            dot = np.einsum('ij,ij->i',method.unit(original),method.unit(updated))
            small,large,rotated = ratio<policy['min_area_ratio'],ratio>policy['max_area_ratio'],dot<policy['min_normal_dot']
            fail = small | large | rotated
            steps.append(dict(halvings=half,scale=float(scale),area_low=int(small.sum()),area_high=int(large.sum()),
                              normal_low=int(rotated.sum()),union=int(fail.sum()),min_face_area_ratio=float(ratio.min()),
                              max_face_area_ratio=float(ratio.max()),min_face_normal_dot=float(dot.min())))
            ratios.append(ratio)
            dots.append(dot)
            if not fail.any():
                valid = True
                break
            scale *= .5
    numeric = out/'proposed-and-faces.npz'
    with numeric.open('xb') as stream:
        np.savez_compressed(stream,u=u,proposal=displacement,pinned=pinned,pinned_faces=pinned_faces,altitude=altitude,
                            area_ratio=ratios,normal_dot=dots)
    diagnostics = dict(cg_iterations=len(iterations),cg_exit=int(info),relative_residual=float(residual),
                       pinned_faces=int(pinned_faces.sum()),pinned_vertices=len(pinned),
                       conditioning_max_displacement=0.,conditioning_faces_changed=0,
                       max_proposed_displacement=float(np.max(np.abs(u))),steps=steps,
                       accepted=valid,numeric=g.item(numeric))
    g.write(out/'validity.json',diagnostics)
    require(valid,'V2 constrained solve has no valid step within the frozen trust region')
    require(np.array_equal(q[pinned],v[pinned].astype(np.float32)),'Fixed mesh vertices moved')
    return q,drive,dict(steps[-1],cg_iterations=len(iterations),relative_residual=float(residual),
                        pinned_vertices=len(pinned),validity=g.item(out/'validity.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-sha256',required=True)
    args = parser.parse_args()
    digest = g.digest(FREEZE)
    f = g.read(FREEZE)
    require(digest==args.freeze_sha256 and f==proposal(),'Detached V2 freeze')
    require(len(os.sched_getaffinity(0))==4 and os.environ.get('CUDA_VISIBLE_DEVICES')=='',
            'Wrong CPU execution boundary')
    require(not subprocess.check_output(['git','status','--porcelain']),'Expected clean frozen source')
    commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    OUTPUT.mkdir(exist_ok=False)
    identity = dict(protocol=PROTOCOL,commit=commit,freeze_sha256=digest)
    g.write(OUTPUT/'execution.json',dict(identity,freeze=f))
    def constrained(v,faces,normals,target,confidence,policy):
        return integrate(v,faces,normals,target,confidence,policy,OUTPUT)

    with patch.object(method,'integrate',constrained):
        method.refine(f['inputs'],f['work'],OUTPUT,identity)
    from experiments import score_smoothcylinder_proxy_normals as offline
    offline.score(f,OUTPUT,identity)
    require(sum(x.stat().st_size for x in OUTPUT.iterdir())<=f['resources']['output_MiB']*2**20,'Output ceiling')


if __name__=='__main__':
    main()
