"""Postprocess sealed Smoothcylinder scores and mesh-only top-cap sections.

This reporting performs no neural queries or ray casting. The centroid map is
a projected-area-weighted diagnostic; it is not a first-hit depth raster.
"""
import argparse
from pathlib import Path
import statistics
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from benchmarks import bell_nero_gate29 as g, sphere_pair as pair
from benchmarks.bell_geometry_e11 import mesh_arrays
from experiments import recover_smoothcylinder_transfer as completion
from infrastructure.signatures import require

ARMS=('N-A','T-A')
STEPS=(50000,150000,300000)
RADIUS=.283
TOP=.300


def camera_quantile(rows,key,q):
    values=[r[key]['percentiles'][q] for r in rows if r[key]['count']]
    return dict(value=statistics.median(values) if values else None,cameras=len(values))


def counts(rows):
    return {key:sum(r[key] for r in rows) for key in
            ('reference','valid_reference_normals','paired','qualified_normals','missed')}


def region_summary(data):
    summary={}
    for name,entry in data['meshes'].items():
        regions={}
        for region in ('all','sidewall','top_cap','bottom_cap','rim_band','unclassified'):
            rows=[c[region] for c in entry['cameras'].values()]
            result=counts(rows)
            result.update(
                depth_median=camera_quantile(rows,'axial_absolute','median'),
                depth_p95=camera_quantile(rows,'axial_absolute','p95'),
                signed_depth_median=camera_quantile(rows,'axial_signed','median'),
                normal_median=camera_quantile(rows,'angle','median'),
                normal_p95=camera_quantile(rows,'angle','p95'))
            regions[region]=result
        summary[name]=dict(regions=regions,topology=entry.get('topology'),orientation=entry.get('orientation'),
                           trajectory=data['trajectory'][name],empty=entry['empty'])
    return summary


def common_summary(data):
    results={}
    for step,cameras in data['common_held'].items():
        results[step]={}
        for a in ARMS:
            rows=[v[a] for v in cameras.values()]
            results[step][a]=dict(depth_pixels=sum(r['abs_depth']['count'] for r in rows),
                normal_pixels=sum(r['normal']['count'] for r in rows),
                depth_median=camera_quantile(rows,'abs_depth','median'),
                depth_p95=camera_quantile(rows,'abs_depth','p95'),
                normal_median=camera_quantile(rows,'normal','median'),
                normal_p95=camera_quantile(rows,'normal','p95'))
    return results


def weighted_quantiles(value,weights):
    if not len(value):
        return None
    order=np.argsort(value)
    cum=np.cumsum(weights[order])
    require(cum[-1]>0,'Degenerate projected area')
    return dict(zip(('p01','p05','median','p95','p99'),
                    np.interp(np.array([.01,.05,.5,.95,.99])*cum[-1],cum,value[order]).tolist()))


def top_centroids(v,t):
    tri=v[t].astype(np.float64)
    # Restrict to the upper half and wholly inside the same radial interior
    # used by the depth region. Include all surfaces, including any folds.
    keep=(tri[...,2]>0).all(1)&(np.linalg.norm(tri[...,:2],axis=-1)<RADIUS).all(1)
    tri=tri[keep]
    center=tri.mean(1)
    cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    area=np.linalg.norm(cross,axis=1)/2
    projected=abs(cross[:,2])/2
    nonzero=projected>0
    center,area,projected=center[nonzero],area[nonzero],projected[nonzero]
    offset=center[:,2]-TOP
    radius=np.linalg.norm(center[:,:2],axis=1)
    def subset(mask):
        z=offset[mask]
        w=projected[mask]
        support=w.sum()
        return dict(triangles=len(z),projected_area=float(support),
                    height_offset=weighted_quantiles(z,w),
                    projected_fraction_below_005=float(w[z<-.005].sum()/support) if support else None,
                    projected_fraction_above_005=float(w[z>.005].sum()/support) if support else None,
                    projected_fraction_below_01=float(w[z<-.01].sum()/support) if support else None,
                    projected_fraction_above_01=float(w[z>.01].sum()/support) if support else None)
    output=dict(interior=subset(np.ones(len(offset),bool)),
                radial_bands={f'{a:.3f}-{b:.3f}':subset((radius>=a)&(radius<b))
                              for a,b in ((0,.1),(.1,.2),(.2,RADIUS))},
                projected_area_ratio_to_nominal_interior=float(projected.sum()/(np.pi*RADIUS**2)))
    edges=np.linspace(-.3,.3,61)
    area_map=np.histogram2d(center[:,0],center[:,1],bins=(edges,edges),weights=projected)[0]
    zmap=np.histogram2d(center[:,0],center[:,1],bins=(edges,edges),weights=projected*offset)[0]
    height=np.divide(zmap,area_map,out=np.full_like(zmap,np.nan),where=area_map>0)
    return output,height


def sections(v,t,axis):
    """Exact planar intersections of triangles with x=0 or y=0."""
    x=v[t].astype(np.float64)
    x=x[(x[...,axis].min(axis=1)<=0)&(x[...,axis].max(axis=1)>=0)]
    segments=[]
    for tri in x:
        points=[]
        for a,b in ((0,1),(1,2),(2,0)):
            p,q=tri[a],tri[b]
            u,w=p[axis],q[axis]
            if u==0:
                points.append(p)
            if u*w<0:
                points.append(p+(q-p)*(-u)/(w-u))
        unique=np.unique(np.asarray(points),axis=0) if points else np.empty((0,3))
        if len(unique)==2:
            segments.append(unique[:,[1-axis,2]])
        elif len(unique)==3:
            for a,b in ((0,1),(1,2),(2,0)):
                segments.append(unique[[a,b]][:,[1-axis,2]])
    return np.asarray(segments).reshape(-1,2,2)


def reference_cap(f):
    poses=g.read(g.check(Path(f['held_calibration']['path']),f['held_calibration']['identity']))
    all_z=[]
    for i in pair.HELD:
        pose,k=map(np.asarray,poses[str(i)])
        name=f'depth/Image{i:04}.png'
        with Image.open(g.check(Path(f['input_root'])/name,f['held_depth'][name])) as im:
            depth=np.asarray(im)
        y,x=np.nonzero(depth<65535)
        z=depth[y,x].astype(np.float64)*7.5/65535
        camera=np.column_stack(((x+.5-k[0,2])/k[0,0]*z,
                                (y+.5-k[1,2])/k[1,1]*z,z))
        world=(camera-pose[:,3])@pose[:,:3]
        choose=(abs(world[:,2]-.300)<.003)&(np.linalg.norm(world[:,:2],axis=1)<RADIUS)
        all_z.append(world[choose,2])
    z=np.concatenate(all_z)
    return dict(held_cap_pixels=len(z),offset_quantiles=dict(zip(('p01','p05','median','p95','p99'),
                                                               np.quantile(z-TOP,[.01,.05,.5,.95,.99]).tolist())))


def analyze(root,dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    f=g.read(root/'freeze.json')
    require(f['protocol']==completion.PROTOCOL,'Unexpected completion')
    require((root/'host-exit-code.txt').read_text().strip()=='0' and
            (root/'verify-exit-code.txt').read_text().strip()=='0','Incomplete frozen execution')
    verification=g.read(root/'verification-manifest.json')
    data=g.read(g.check(root/'depth-verification.json',verification['score']))
    require(data['primary_ray_slots']==f['scoring']['primary_ray_slots'],'Depth evaluation work mismatch')
    dest.mkdir(parents=True,exist_ok=False)
    summary=dict(decision=data['decision'],primary_ray_slots=data['primary_ray_slots'],regions=region_summary(data),
                 common_held=common_summary(data),reference_cap=reference_cap(f),top_cap_mesh={},
                 original=f['original'],completion=dict(source=str(root),freeze=g.item(root/'freeze.json'),
                    authorization=g.item(root/'authorization.json'),receipts={},artifacts={}))
    maps,sec={},{}
    for a in ARMS:
        evroot=root/a/'evaluate'
        receipt=g.read(g.check(evroot/'evaluation.json',verification['evaluations'][a]))
        require((root/a/'evaluate-exit-code.txt').read_text().strip()=='0'
                and (root/a/'evaluate-container-absent.txt').read_text().strip()=='absent'
                and receipt['status']=='complete' and receipt['checkpoint_loads']==3
                and [row['step'] for row in receipt['steps']]==list(STEPS),'Invalid endpoint receipt')
        summary['completion']['receipts'][a]=dict(identity=verification['evaluations'][a],
                wall_seconds=receipt['wall_seconds'],peak_cuda_allocated_bytes=receipt['peak_cuda_allocated_bytes'],
                peak_RSS_bytes=receipt['peak_RSS_bytes'],exit=g.item(root/a/'evaluate-exit-code.txt'),
                cleanup=g.item(root/a/'evaluate-container-absent.txt'),steps=[])
        for row in receipt['steps']:
            s=row['step']
            key=f'{a}-{s}'
            summary['completion']['receipts'][a]['steps'].append(dict(step=s,grid_tiles=row['grid_tiles'],
                MC_attempts=row['MC_attempts'],MC_returns=row['MC_returns'],checkpoint=row['checkpoint'],
                network_sha256=row['network_sha256'],mesh=row.get('mesh'),official=row.get('official')))
            if row.get('no_supported_surface'):
                continue
            v,t=mesh_arrays(g.check(evroot/str(s)/'candidate.ply',row['mesh']))
            values,grid=top_centroids(v,t)
            summary['top_cap_mesh'][key]=values
            maps[key]=grid
            sec[key]=[sections(v,t,axis) for axis in (0,1)]

    fig,axes=plt.subplots(3,2,figsize=(7,9),layout='constrained')
    # Same signed offset limits across every map; values outside the scale
    # remain recorded in the numeric summary.
    for i,s in enumerate(STEPS):
        for j,a in enumerate(ARMS):
            ax=axes[i,j]
            z=maps.get(f'{a}-{s}')
            if z is not None:
                im=ax.imshow(z.T,origin='lower',extent=(-.3,.3,-.3,.3),cmap='coolwarm',vmin=-.06,vmax=.06)
            ax.add_patch(plt.Circle((0,0),RADIUS,fill=False,lw=.65,ls=':',color='k'))
            ax.set(title=f'{a} · {s//1000}k',xlabel='World x',ylabel='World y',aspect='equal')
    fig.colorbar(im,ax=axes,label='Mean signed height offset (scene units)',shrink=.8,extend='both')
    fig.savefig(dest/'top-cap-height-maps.png',dpi=210)
    plt.close(fig)

    fig,axes=plt.subplots(3,2,figsize=(9,7),layout='constrained',sharex=True,sharey=True)
    for i,s in enumerate(STEPS):
        for j,axis in enumerate((0,1)):
            ax=axes[i,j]
            ax.plot([-RADIUS,RADIUS],[TOP,TOP],'--',color='0.3',lw=1,label='Reference cap interior')
            for a,color in [('N-A','#276794'),('T-A','#b05027')]:
                segments=sec.get(f'{a}-{s}')
                if segments is not None:
                    ax.add_collection(LineCollection(segments[axis],colors=color,linewidths=1.25,label=a))
            ax.set(xlim=(-.32,.32),ylim=(.22,.37),title=f'{s//1000}k · plane {"x" if axis==0 else "y"}=0',
                   xlabel='World y' if axis==0 else 'World x',ylabel='World z')
    axes[0,0].legend(frameon=False,fontsize=8,loc="lower right")
    fig.savefig(dest/'top-cap-sections.png',dpi=220)
    plt.close(fig)

    fig,axes=plt.subplots(2,3,figsize=(10,5.2),layout='constrained')
    for j,region in enumerate(('top_cap','sidewall','rim_band')):
        for a,color in [('N-A','#276794'),('T-A','#b05027')]:
            rows=[summary['regions'][f'{a}-{s}-shared']['regions'][region] for s in STEPS]
            for i,key,label in [(0,'depth_p95','Held depth p95'),(1,'normal_p95','Held normal p95 (°)')]:
                axes[i,j].plot([50,150,300],[r[key]['value'] for r in rows],'-o',color=color,label=a)
                axes[i,j].set(title=region.replace('_',' ') if i==0 else '',xlabel='Updates (thousands)',ylabel=label)
    axes[0,0].legend(frameon=False,fontsize=8,loc="lower right")
    fig.savefig(dest/'regional-geometry-trajectories.png',dpi=210)
    plt.close(fig)
    for name in ('depth-verification.json','depth-trajectory.png','verification-manifest.json',
                 'host-exit-code.txt','verify-exit-code.txt','authorization.json','freeze.json','host-console.txt','verify-console.txt','image-id.txt'):
        summary['completion']['artifacts'][name]=g.item(root/name)
    summary['official_shared_metrics_identical']=all(
        data['meshes'][f'{a}-{s}-official']==data['meshes'][f'{a}-{s}-shared'] for a in ARMS for s in STEPS)
    summary['execution_wall_seconds']=(root/'host-exit-code.txt').stat().st_mtime-(root/'authorization.json').stat().st_mtime
    summary['verification_phase_wall_interval_seconds']=(root/'host-exit-code.txt').stat().st_mtime-(root/'T-A/evaluate-exit-code.txt').stat().st_mtime
    a,b=(summary['common_held']['300000'][arm]['depth_median']['value'] for arm in ARMS)
    ia,ib=(summary['regions'][f'{arm}-300000-shared']['trajectory']['IoU'] for arm in ARMS)
    summary['primary_decision_detail']=dict(NA_common_depth_median=a,TA_common_depth_median=b,
        margin=max(f['scoring']['registration_floor'],f['scoring']['common_depth_relative_margin']*a),
        no_harm_IoU_floor=f['scoring']['background_iou_harm'],TA_minus_NA=b-a,IoU_gain=ib-ia)
    g.write(dest/'summary.json',summary)
    print('Frozen decision:',data['decision'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    analyze(args.root,args.destination)
