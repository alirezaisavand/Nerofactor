"""Held depth and mesh-only cap scoring for the single guided history."""
from pathlib import Path

import numpy as np
from PIL import Image

from benchmarks.bell_geometry_e11 import mesh_arrays
from benchmarks.bell_geometry_gate102 import topology
from experiments import report_smoothcylinder_completion as cap
from experiments import run_smoothcylinder_normal as p
from experiments import score_sphere_nero as native
from experiments import smoothcylinder_depth_score as depth
from experiments import sphere_replication_metrics as orientation
from infrastructure.signatures import require

g=p.g
pair=p.transfer.pair
REGIONS=('all','top_cap','sidewall','rim_band')


def summarize(rows):
    result={}
    for region in REGIONS:
        records=[x[region] for x in rows]
        out=cap.counts(records)
        for label,key,q in (('depth_median','axial_absolute','median'),('depth_p95','axial_absolute','p95'),
                            ('signed_depth','axial_signed','median'),('normal_median','angle','median'),
                            ('normal_p95','angle','p95')):
            out[label]=cap.camera_quantile(records,key,q)
        if region=='all':
            fp=sum(x['fp'] for x in records)
            out.update(excess=fp,IoU=out['paired']/(out['reference']+fp))
        result[region]=out
    return result


def comparison(summary,f):
    rules=f['scoring']['decision']
    a,b=(summary['cap'][n] for n in ('Control-50000','T-A-50000'))
    da,db=(summary['common'][n] for n in ('Control','T-A'))
    full_a,full_b=(summary['own'][n]['all'] for n in ('Control-50000','T-A-50000'))

    def value(row,region,key):
        field=row[region][key]
        return field['value'] if field['cameras']>=rules['min_cameras'] else None
    if any(x['interior']['height_offset'] is None for x in (a,b)):
        return dict(decision='inconclusive',reason='Undefined cap triangle support')
    qa,qb=(x['interior']['height_offset'] for x in (a,b))
    uplift=abs(qa['median'])-abs(qb['median'])
    spread=(qa['p95']-qa['p05'])-(qb['p95']-qb['p05'])
    iou=full_b['IoU']-full_a['IoU']
    x,y=(value(d,'top_cap','depth_median') for d in (da,db))
    regional={}
    for region in ('sidewall','rim_band'):
        start,end=(value(d,region,'depth_median') for d in (da,db))
        na,nb=(value(d,region,'normal_p95') for d in (da,db))
        regional[region]=(None if None in (start,end,na,nb) else
                          end-start<=max(rules['depth_floor'],rules['depth_relative']*start)
                          and nb-na<=rules['normal_harm_deg'])
    adequate=min(a['projected_area_ratio_to_nominal_interior'],b['projected_area_ratio_to_nominal_interior'])>=rules['cap_area_ratio']
    cap_gain=None if x is None or y is None else x-y
    raster_harm=iou < -rules['iou_harm'] or False in regional.values()
    depth_harm=cap_gain is not None and cap_gain<-max(rules['depth_floor'],rules['depth_relative']*x)
    worse_height=uplift<-rules['height_margin'] or spread<-rules['spread_margin']
    improved=(adequate and uplift>rules['height_margin'] and spread>rules['spread_margin']
              and cap_gain is not None and cap_gain>max(rules['depth_floor'],rules['depth_relative']*x)
              and all(z is True for z in regional.values()))
    verdict='harmful' if raster_harm or depth_harm or worse_height else 'promising' if improved else 'inconclusive'
    return dict(decision=verdict,absolute_elevation_improvement=uplift,vertical_spread_improvement=spread,
                common_cap_depth_improvement=cap_gain,IoU_change=iou,regional_nonharm=regional,
                adequate_mesh_cap_support=adequate)


def run(f,args,root):
    import os
    import open3d as o3d

    require(not os.environ.get('CUDA_VISIBLE_DEVICES') and len(os.sched_getaffinity(0))==4
            and np.__version__==f['scoring']['numpy'] and o3d.__version__==f['scoring']['open3d'],'Wrong CPU score environment')
    require((root/'T-A/evaluate-exit-code.txt').read_text().strip()=='0'
            and (root/'T-A/evaluate-container-absent.txt').read_text().strip()=='absent','Incomplete guided extraction')
    args.arm='T-A'
    train_path=root/'T-A/train'
    pair_receipt=g.read(root/'pairing.json')
    require(all(pair_receipt[k]==v for k,v in p.identity(args).items()),'Foreign control pairing')
    train=g.read(g.check(train_path/'training.json',pair_receipt['training']))
    evroot=root/'T-A/evaluate'
    r=g.read(evroot/'evaluation.json')
    require(all(r[k]==v for k,v in p.context(f,args,'evaluate').items()) and r['status']=='complete'
            and r['cleanup_verified'] and r['checkpoint_loads']==len(p.training.STEPS)
            and r['training_receipt']==pair_receipt['training']
            and tuple(x['step'] for x in r['steps'])==p.training.STEPS,'Detached guided mesh capture')
    for name,item in r['artifacts'].items():
        g.check(evroot/name,item)
    from experiments.verify_bell_nero_gate29 import verify_fields
    verify_capture=p.training.sphere.parent.bind_method(verify_fields,[
        ("'official-nero-300000.ply'","('official-nero-%d.ply'%row['step'])"),
    ])
    outside=np.load(g.check(Path(f['outside_mask_path']),f['outside_mask']),mmap_mode='r',allow_pickle=False)
    for row in r['steps']:
        step=row['step']
        key=str(step)
        checkpoint=train['endpoint_checkpoint'] if step==p.training.STOP else train['kept'][key]
        network=train['endpoint_network_sha256'] if step==p.training.STOP else train['retained_network_sha256'][key]
        require(row['checkpoint']==checkpoint and row['network_sha256']==network,'Foreign scoring checkpoint')
        verify_capture(evroot/key,row,outside)
    a,b=p.historical(f)
    mesh_steps={'Control-50000':b/'50000',**{f'T-A-{i}':evroot/str(i) for i in p.training.STEPS}}
    models,own,common,cap_metrics,topologies={},{},{'Control':[],'T-A':[]},{},{}
    maps={}
    for name,folder in mesh_steps.items():
        v,t=mesh_arrays(folder/'candidate.ply')
        db,keep=native.scene(o3d,v,t,4)
        require(db is not None,'Empty guided or control mesh')
        topo,labels,_=topology(v,t[keep])
        raw=np.load(folder/'raw-SDF-grid.npy',mmap_mode='r',allow_pickle=False)
        sign,quality=orientation.outward_signs(v,t[keep],labels,raw,f['scoring']['orientation'])
        models[name]=db,sign
        own[name]={}
        cap_metrics[name],maps[name]=cap.top_centroids(v,t)
        topologies[name]=dict(topology=topo,orientation=quality)

    poses=g.read(g.check(Path(f['held_calibration']['path']),f['held_calibration']['identity']))
    slots=0
    for camera in pair.HELD:
        pose,K=map(np.asarray,poses[str(camera)])
        name=f'depth/Image{camera:04}.png'
        with Image.open(g.check(Path(f['input_root'])/name,f['held_depth'][name])) as im:
            support,z,normal,regions=depth.depth_reference(np.asarray(im),pose,K)
        origin,direction=pair.primary(pose,K,np.arange(pair.SIZE**2))
        rays=np.column_stack((np.broadcast_to(origin,direction.shape),direction)).astype('f4')
        factor=(direction@pose[2,:3]).reshape(support.shape)
        predictions={}
        for name,(model,sign) in models.items():
            slots+=len(rays)
            require(slots<=f['scoring']['primary_ray_slots'],'Held depth work exceeded')
            distance,n,ids=native.cast(model,rays,o3d,4)
            hit=np.isfinite(distance)
            n[hit]*=sign[ids[hit],None]
            n[np.flatnonzero(hit)[sign[ids[hit]]==0]]=np.nan
            pred=hit.reshape(support.shape),distance.reshape(support.shape)*factor,n.reshape(normal.shape)
            predictions[name]=pred
            own[name][str(camera)]=depth.metrics((support,z,normal),pred,regions)
        lookup={arm:predictions[f'{arm}-50000'] for arm in common}
        shared=support & lookup['Control'][0] & lookup['T-A'][0]
        nref=np.where((np.isfinite(lookup['Control'][2]).all(-1)&np.isfinite(lookup['T-A'][2]).all(-1))[...,None],
                      normal,np.nan)
        for arm in common:
            common[arm].append(depth.metrics((shared,z,nref),lookup[arm],regions))
    require(slots==f['scoring']['primary_ray_slots'],'Incomplete held depth score')
    validation=dict(Control=native.lines(a/'validation.jsonl')[:10],guided=native.lines(train_path/'validation.jsonl'))
    require(all([r['step'] for r in rows]==list(range(5000,50001,5000)) for rows in validation.values()),
            'Detached native RGB validation trajectory')
    result=dict(p.identity(args),own={k:summarize(v.values()) for k,v in own.items()},per_camera=own,
                common={k:summarize(v) for k,v in common.items()},cap=cap_metrics,topology=topologies,
                validation=validation,primary_ray_slots=slots,training=g.item(train_path/'training.json'),
                evaluation=g.item(evroot/'evaluation.json'),prior=g.item(root/'prior-admission.json'),
                control=f['control'],orientation=train['orientation'])
    result['screen']=comparison(result,f)
    g.write(root/'geometry-summary.json',result)
    figures(root,maps,result,b=train_path,a=a)
    g.write(root/'verification.json',dict(p.identity(args),summary=g.item(root/'geometry-summary.json'),
                                         figures={n:g.item(root/n) for n in ('cap-screen.png','validation-previews.webp')}))


def figures(root,maps,result,b,a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(2,3,figsize=(10,6),layout='constrained')
    for ax,(name,values) in zip(axes.flat,maps.items()):
        image=ax.imshow(values.T,origin='lower',extent=(-.3,.3,-.3,.3),vmin=-.06,vmax=.06,cmap='coolwarm')
        ax.set(title=name,xlabel='World x',ylabel='World y')
    ax=axes.flat[-1]
    for label,rows in result['validation'].items():
        ax.plot([x['step']/1000 for x in rows],[x['PSNR'] for x in rows],'-o',label=label)
    ax.set(xlabel='Updates (thousands)',ylabel='Validation RGB PSNR')
    ax.legend(fontsize=8,frameon=False)
    fig.colorbar(image,ax=list(axes.flat)[:5],label='Signed elevation above z=.300')
    fig.savefig(root/'cap-screen.png',dpi=170)
    plt.close(fig)
    canvas=Image.new('RGB',(1080,2*290),'white')
    from PIL import ImageDraw
    draw=ImageDraw.Draw(canvas)
    for row,base in enumerate((a,b)):
        for col,step in enumerate(p.training.STEPS):
            relative=f'workspace/data/train_vis/sphere_T-A-val/{step-1}-index-0.jpg'
            with Image.open(base/relative) as source:
                preview=source.convert('RGB')
                preview.thumbnail((270,265))
                canvas.paste(preview,(col*270,row*290+22))
            draw.text((col*270+3,row*290+3),f'{"Control" if row==0 else "Guided"} {step//1000}k',fill='black')
    canvas.save(root/'validation-previews.webp',quality=93)
