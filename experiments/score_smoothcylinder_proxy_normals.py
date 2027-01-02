"""Held RGB-free geometry evaluation of the sealed mesh-only refinement."""
import time
from pathlib import Path

import numpy as np
from PIL import Image

from benchmarks import bell_nero_gate29 as g, sphere_pair as pair
from benchmarks.bell_geometry_e11 import mesh_arrays
from experiments import report_smoothcylinder_completion as cap
from experiments import score_smoothcylinder_normal as normal, score_sphere_nero as native
from experiments import smoothcylinder_depth_score as depth
from infrastructure.signatures import require


def score(f,out,identity):
    import open3d as o3d

    start = time.monotonic()
    r = g.read(out/'refinement.json')
    require(all(r[k]==x for k,x in identity.items()) and r['inputs']==f['inputs']
            and r['policy']==f['policy'] and r['work']==f['work'],'Detached refinement seal')
    g.check(out/'constraints.npz',r['constraints'])
    mesh = f['inputs']['proxy']
    source = g.check(Path(mesh['path']),mesh['identity'])
    dest = g.check(out/'refined.ply',r['mesh'])
    names = ('Control-50000','T-A-50000')
    positions = {}
    fields = {}
    heights = {}
    cap_metrics = {}
    for name,path in zip(names,(source,dest)):
        v,t = mesh_arrays(path)
        fields[name],keep = native.scene(o3d,v,t,4)
        require(keep.all(),'Scoring mesh lost faces')
        if positions:
            require(np.array_equal(positions[names[0]][1],t),'Refinement changed connectivity')
        positions[name] = (v,t)
        cap_metrics[name],heights[name] = cap.top_centroids(v,t)
    evaluation = f['evaluation']
    poses = g.read(g.check(Path(evaluation['calibration']['path']),evaluation['calibration']['identity']))
    own = {name:[] for name in names}
    common = {'Control':[],'T-A':[]}
    per_camera = {}
    pixels = np.arange(pair.SIZE**2)
    work = 0
    examples = None
    for i in pair.HELD:
        pose,K = map(np.asarray,poses[str(i)])
        entry = evaluation['depth'][str(i)]
        with Image.open(g.check(Path(entry['path']),entry['identity'])) as image:
            valid,z,n,regions = depth.depth_reference(np.asarray(image),pose,K)
        origin,direction = pair.primary(pose,K,pixels)
        rays = np.column_stack((np.broadcast_to(origin,direction.shape),direction)).astype(np.float32)
        factor = (direction@pose[2,:3]).reshape(z.shape)
        predictions = {}
        rows = per_camera[str(i)] = {}
        for name in names:
            distance,nn,_ = native.cast(fields[name],rays,o3d,4)
            work += len(rays)
            hit = np.isfinite(distance).reshape(z.shape)
            nn = nn.reshape(n.shape)*f['inputs']['outward_sign']
            pred = predictions[name] = (hit,distance.reshape(z.shape)*factor,nn)
            metrics = depth.metrics((valid,z,n),pred,regions)
            own[name].append(metrics)
            rows[name] = metrics
        shared = valid & predictions[names[0]][0] & predictions[names[1]][0]
        for key,name in zip(common,names):
            rows[key+'_common'] = depth.metrics((shared,z,n),predictions[name],regions)
            common[key].append(rows[key+'_common'])
        if i==pair.HELD[4]:
            examples = [np.where(shared,predictions[name][1]-z,np.nan) for name in names]
    require(work==f['work']['held_casts'],'Held ray count differs')
    summary = dict(identity,cap=cap_metrics,own={k:normal.summarize(v) for k,v in own.items()},
                   common={k:normal.summarize(v) for k,v in common.items()},per_camera=per_camera)
    result = normal.comparison(summary,f)
    recall = {}
    for region in ('sidewall','rim_band'):
        a,b = (summary['own'][k][region] for k in names)
        require(a['reference']==b['reference']>0,'Regional reference support changed')
        recall[region] = (b['paired']-a['paired'])/a['reference']
    no_intersections = r['intersecting_face_pairs']['new']==0
    topology = r['topology']
    valid = no_intersections and not any(topology[x] for x in
                                       ('open_boundary_edges','nonmanifold_edges','inconsistent_two_face_edges'))
    result.update(regional_recall_change=recall,mesh_validity=valid,validation_PSNR='inapplicable_mesh_only')
    if not valid or any(v<-f['scoring']['nonharm']['regional_recall_harm'] for v in recall.values()):
        result['decision'] = 'harmful'
    figure(out,heights,positions,examples)
    g.write(out/'evaluation.json',dict(summary,screen=result,held_casts=work,refinement=g.item(out/'refinement.json'),
                 figure=g.item(out/'refinement-comparison.png'),seconds=time.monotonic()-start))


def figure(out,heights,positions,examples):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    fig,ax = plt.subplots(2,3,figsize=(11,6.5),layout='constrained')
    for i,((name,array),model) in enumerate(zip(heights.items(),('Original T-A','Refined mesh'))):
        im = ax[0,i].imshow(array.T,origin='lower',extent=(-.3,.3,-.3,.3),
                            cmap='coolwarm',vmin=-.06,vmax=.06)
        ax[0,i].set(title=model+' cap elevation',xlabel='World x',ylabel='World y')
        fig.colorbar(im,ax=ax[0,i],shrink=.72,label='World z offset')
        im = ax[1,i].imshow(examples[i],cmap='coolwarm',vmin=-.06,vmax=.06)
        ax[1,i].set(title=model+' • held depth error',xticks=[],yticks=[])
        fig.colorbar(im,ax=ax[1,i],shrink=.72,label='Axial error')
        segments = cap.sections(*positions[name],0)
        ax[0,2].add_collection(LineCollection(segments,linewidth=.9,label=model,
                                               color=('#a45e34','#287361')[i]))
    ax[0,2].axhline(cap.TOP,ls=':',color='.4')
    ax[0,2].set(xlim=(-.32,.32),ylim=(.24,.4),xlabel='Section y',ylabel='World z',title='Cap cross-section at x=0')
    ax[0,2].legend(frameon=False)
    with np.load(out/'constraints.npz',allow_pickle=False) as evidence:
        confidence=evidence['confidence']; displacement=evidence['displacement']
    ax[1,2].hexbin(confidence,displacement,gridsize=35,bins='log',mincnt=1,cmap='viridis')
    ax[1,2].set(xlabel='Fitting consensus weight',ylabel='Displacement (scene units)',title='Vertex correction')
    fig.savefig(out/'refinement-comparison.png',dpi=175)
    plt.close(fig)
