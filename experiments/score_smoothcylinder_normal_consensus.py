"""Offline scoring of sealed consensus targets. This module alone opens reference depth."""
import os
from pathlib import Path
import resource
import statistics
import time

import numpy as np
from PIL import Image

from experiments import smoothcylinder_depth_score as depth
from experiments import smoothcylinder_normal_consensus as p
from infrastructure.signatures import require

g=p.g
GATE=dict(min_reference_sites=16,min_views=12,view_pass_fraction=.80,min_coverage=.80,
          cap=dict(median=20.,p90=40.),sidewall=dict(median=25.,p90=45.),
          cap_paired_p90_gain_deg=5.,sidewall_rim_p90_harm_deg=3.,
          radial_edges=[0.,.1,.2,.283],min_radial_coverage=.70,
          elevation_edges=[-90.,30.,45.,60.,75.,90.],min_elevation_views=6,
          min_elevation_pass_fraction=.65,confidence_edges=[0.,.25,.5,.75,1.001],
          example_cameras=['1','51','75','99'],seconds=900)
REGIONS=('all','top_cap','sidewall','rim_band')


def score_error(n,ref,mask,denominator):
    return p.normals.angles(p.normals.angle(n[mask],ref[mask]),denominator)


def summarize(rows):
    result={}
    for name in ('raw','consensus','raw_matched','consensus_matched'):
        records=[r[name] for r in rows]
        metrics=[x['median_p90_p95'] for x in records if x['count']>0]
        result[name]=dict(count=sum(x['count'] for x in records),denominator=sum(x['denominator'] for x in records),
            median_of_view_quantiles=np.median(metrics,axis=0).tolist() if metrics else None)
    return result


def readiness(by_view,radial,bins):
    gates={}
    for name in ('top_cap','sidewall'):
        threshold=GATE['cap' if name=='top_cap' else name]
        rows=[row[name] for row in by_view.values() if row[name]['reference']>=GATE['min_reference_sites']]
        def passes(x):
            row=x['consensus']
            errors=row['median_p90_p95']
            return errors is not None and row['coverage']>=GATE['min_coverage'] and errors[0]<=threshold['median'] and errors[1]<=threshold['p90']
        n=sum(passes(row) for row in rows)
        gates[name]=dict(eligible=len(rows),passing=n,passed=len(rows)>=GATE['min_views'] and n>=GATE['view_pass_fraction']*len(rows))
    for name in ('top_cap','sidewall','rim_band'):
        deltas=[]
        for row in by_view.values():
            values=row[name]
            a,b=(values[k]['median_p90_p95'] for k in ('raw_matched','consensus_matched'))
            if a is not None and b is not None and values['consensus_matched']['count']>=GATE['min_reference_sites']:
                deltas.append(a[1]-b[1])
        gain=statistics.median(deltas) if deltas else None
        limit=GATE['cap_paired_p90_gain_deg'] if name=='top_cap' else -GATE['sidewall_rim_p90_harm_deg']
        gates[f'{name}_paired_gain']=dict(degrees=gain,views=len(deltas),
                passed=len(deltas)>=GATE['min_views'] and gain>=limit)
    gates['cap_radial']=dict(rows=radial,passed=all(x['reference']>0 and x['coverage']>=GATE['min_radial_coverage'] for x in radial))
    eligible=[x for x in bins if x['eligible']>=GATE['min_elevation_views']]
    gates['cap_by_elevation']=dict(rows=bins,passed=bool(eligible and all(
        x['passing']>=GATE['min_elevation_pass_fraction']*x['eligible'] for x in eligible)))
    return dict(passed=all(row['passed'] for row in gates.values()),checks=gates)


def run(f,out,identity):
    start=time.monotonic()
    require(f['evaluation']==GATE,'Detached scoring policy')
    work=g.read(out/p.CONSTRUCTION)
    require(all(work[k]==v for k,v in identity.items()) and work['inputs']==f['inputs']
            and set(work['files'])==set(p.FITTING),'Unsealed construction')
    require(len(os.sched_getaffinity(0))==4 and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Unexpected scoring environment')
    data=f['reference']
    cams=g.read(p.file(f['inputs']['calibration']))
    pred=g.read(p.file(f['inputs']['predictions_receipt']))
    rows,examples={},{}
    confidence={r:[[] for _ in range(len(GATE['confidence_edges'])-1)] for r in REGIONS}
    radial=np.zeros((3,3),np.int64)
    pixels=p.LATTICE.ravel()
    y,x=np.divmod(pixels,p.pair.SIZE)
    for camera in p.FITTING:
        pose,K=map(np.asarray,cams[camera])
        origin,direction=p.pair.primary(pose,K,pixels)
        reference_path=p.file(data[camera])
        with Image.open(reference_path) as im:
            support,z,normal,regions=depth.depth_reference(np.asarray(im),pose,K)
        ref=normal[y,x]
        usable=np.isfinite(ref).all(-1)
        region_masks=dict(all=support[y,x],**{r:regions[r][y,x] for r in REGIONS[1:]})
        with np.load(g.check(out/f'view-{camera}.npz',work['files'][camera]),allow_pickle=False) as captured:
            numeric={k:captured[k] for k in captured.files}
        idx=numeric['i']
        np.testing.assert_array_equal(pixels[idx],numeric['pixels'])
        require(np.array_equal(idx,np.unique(idx)),'Ambiguous proxy sample')
        candidate=np.zeros((len(pixels),3),np.float32)
        candidate[idx]=numeric['normal']
        valid=np.zeros(len(pixels),bool)
        valid[idx]=numeric['valid']
        conf=np.zeros(len(pixels),np.float32)
        conf[idx]=numeric['confidence']
        raw,v=p.read_normal(Path(f['inputs']['prediction_folder']),pred['records'][camera])
        a=p.normals.model_to_world(raw[y,x],pose)[0]
        valid_a=v[y,x]&((a*-direction).sum(-1)>=p.POLICY['receiver_facing'])
        rows[camera]={'elevation':float(np.rad2deg(np.arctan2(origin[2],np.linalg.norm(origin[:2]))))}
        for name,mask in region_masks.items():
            q=usable&mask
            raw_support=q&valid_a
            consensus_support=q&valid
            matched=raw_support&consensus_support
            n=int(q.sum())
            rows[camera][name]=dict(reference=n,proxy=int(q[idx].sum()),
                 raw=score_error(a,ref,raw_support,n),consensus=score_error(candidate,ref,consensus_support,n),
                 raw_matched=score_error(a,ref,matched,n),consensus_matched=score_error(candidate,ref,matched,n))
            if matched.any():
                e=p.normals.angle(candidate[matched],ref[matched])
                base=p.normals.angle(a[matched],ref[matched])
                for j,(left,right) in enumerate(zip(GATE['confidence_edges'],GATE['confidence_edges'][1:])):
                    within=(conf[matched]>=left)&(conf[matched]<right)
                    confidence[name][j].append(np.column_stack((e[within],base[within],conf[matched][within])))
        pixel_camera=np.stack(((x+.5-K[0,2])/K[0,0],(y+.5-K[1,2])/K[1,1],np.ones(len(x))),axis=1)
        world=(pixel_camera*z[y,x,None]-pose[:,3])@pose[:,:3]
        rho=np.linalg.norm(world[:,:2],axis=1)
        ref_cap=usable&region_masks['top_cap']
        for i,(lo,hi) in enumerate(zip(GATE['radial_edges'],GATE['radial_edges'][1:])):
            ring=(rho>=lo)&(rho<hi)&ref_cap
            radial[i]+=np.array([ring.sum(),(ring&valid).sum(),(ring&valid&valid_a).sum()])
        if camera in GATE['example_cameras']:
            # World normals expressed in the receiving optical frame for display.
            common=valid&valid_a&usable&region_masks['all']
            pictures=[vector@pose[:,:3].T for vector in (ref,a,candidate)]
            examples[camera]=[np.where(common[:,None],.5*x+.5,np.nan).reshape(*p.LATTICE.shape,3) for x in pictures]
        require(time.monotonic()-start<GATE['seconds'],'Offline scoring ceiling exceeded')
    counts=[dict(reference=int(n),consensus=int(m),matched=int(c),coverage=float(m/max(1,n))) for n,m,c in radial]
    bins=[]
    for lo,hi in zip(GATE['elevation_edges'],GATE['elevation_edges'][1:]):
        cams=[r for r in rows.values() if lo<=r['elevation']<hi]
        cap=[r['top_cap'] for r in cams if r['top_cap']['reference']>=GATE['min_reference_sites']]
        passed=sum(x['consensus']['coverage']>=GATE['min_coverage']
                   and x['consensus']['median_p90_p95'] is not None
                   and x['consensus']['median_p90_p95'][0]<=GATE['cap']['median']
                   and x['consensus']['median_p90_p95'][1]<=GATE['cap']['p90'] for x in cap)
        bins.append(dict(range=[lo,hi],eligible=len(cap),passing=passed,
                         regions={name:summarize([r[name] for r in cams]) for name in REGIONS}))
    for name,groups in confidence.items():
        confidence[name]=[]
        for j,group in enumerate(groups):
            v=np.concatenate(group) if group else np.empty((0,3))
            confidence[name].append(dict(range=GATE['confidence_edges'][j:j+2],count=len(v),
                consensus=p.normals.angles(v[:,0],len(v)),raw=p.normals.angles(v[:,1],len(v)),
                mean_confidence=float(v[:,2].mean()) if len(v) else None))
    pooled={name:summarize([r[name] for r in rows.values()]) for name in REGIONS}
    decision=readiness(rows,counts,bins)
    figures(out,examples,bins,confidence)
    g.write(out/'evaluation.json',dict(identity,construction=g.item(out/p.CONSTRUCTION),gate=decision,
              regions=pooled,radial=counts,elevation=bins,confidence=confidence,views=rows,
              seconds=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
              figures={n:g.item(out/n) for n in ('matched-normal-panels.png','confidence-elevation.png')}))


def figures(out,examples,bins,confidence):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(len(examples),3,figsize=(6.7,8),layout='constrained')
    for row,(camera,panels) in enumerate(examples.items()):
        for col,values in enumerate(panels):
            ax=axes[row,col]
            ax.imshow(np.nan_to_num(values,nan=.17))
            ax.set_xticks([]);ax.set_yticks([])
            if row==0:
                ax.set_title(('Depth reference','Raw prediction','Consensus')[col])
            if col==0:
                ax.set_ylabel(f'Camera {camera}')
    fig.savefig(out/'matched-normal-panels.png',dpi=170)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    for key,label in (('raw_matched','Raw'),('consensus_matched','Consensus')):
        pts=[]
        for row in bins:
            q=row['regions']['top_cap'][key]['median_of_view_quantiles']
            if q is not None:
                a,b=row['range']
                pts.append((max(0,a)+(b-max(0,a))/2,q[1]))
        if pts:
            axes[0].plot(*np.asarray(pts).T,'-o',label=label)
    axes[0].set(xlabel='Camera elevation bin midpoint (°)',ylabel='Cap matched camera-median p90 (°)')
    axes[0].legend(frameon=False)
    for name in REGIONS[1:]:
        v=[(x['mean_confidence'],x['consensus']['median_p90_p95'][0]) for x in confidence[name] if x['count']]
        if v: axes[1].plot(*np.asarray(v).T,'-o',label=name.replace('_',' '))
    axes[1].set(xlabel='Mean consensus confidence within bin',ylabel='Pooled median signed error (°)')
    axes[1].legend(frameon=False)
    fig.savefig(out/'confidence-elevation.png',dpi=185)
    plt.close(fig)
