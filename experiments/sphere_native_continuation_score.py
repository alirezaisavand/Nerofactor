"""File-only successor admission, sampling audit and endpoint scientific reporting."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import statistics

import numpy as np

from benchmarks import sphere_native_continuation as p
from experiments import score_sphere_nero as original
from experiments import sphere_native_pilot_score as pilot
from infrastructure.signatures import require
from scientific_variants.geometry_tensor_ide_v1 import bind_method

g=p.g


def receipt(f,args,path,phase,arm):
    row=g.read(path)
    context=p.pilot.context(f,SimpleNamespace(arm=arm,commit=args.commit,freeze_sha256=args.freeze_sha256,
                                               authorization_sha256=args.authorization_sha256),phase)
    require(all(row.get(k)==v for k,v in context.items()) and row['status']=='complete' and row['cleanup_verified'],
            'Continuation receipt differs')
    return row


def admission(f,args,root):
    witnesses={}
    identities={}
    for arm in p.ARMS:
        trials=[]
        for phase in ('replay-a','replay-b'):
            report=root/arm/phase/'evaluation.json'
            r=receipt(f,args,report,phase,arm)
            require((root/arm/(phase+'-exit-code.txt')).read_text().strip()=='0'
                    and (root/arm/(phase+'-container-absent.txt')).read_text().strip()=='absent'
                    and r['adam_returns']==p.START+1 and r['checkpoint_loads']==1
                    and r['observed_ray_batches']==p.START+1,'Incomplete bounded successor')
            g.check(report.parent/'ray-and-rng.sha256',r['artifacts']['ray-and-rng.sha256'])
            trials.append(r['successor'])
            identities[arm+'/'+phase]=g.item(report)
        require(trials[0]==trials[1],'Independent successor witnesses differ')
        witnesses[arm]=trials[0]
    g.write(root/'successor.json',witnesses)
    g.write(root/'successor-admission.json',dict(receipts=identities,witness=g.item(root/'successor.json'),
                  reproducible_restoration=True,uninterrupted_equivalence_established=False))


def completed(f,args,train):
    r=receipt(f,args,train/'training.json','train',args.arm)
    work=f['work']
    require(r['adam_returns']==300000 and r['checkpoint_loads']==1
            and r['validation_calls']==work['validation_calls']
            and r['periodic_saves']==work['periodic_saves']
            and r['observed_ray_batches']==300000 and r['observed_shuffles']==1
            and r['scheduler']['end_iter']==300000 and r['implementation']==f['implementation']
            and set(r['kept'])=={'150000'},'Incomplete resumed history')
    for key in ('train','validation'):
        require(r['ray_counts'][key]==work[key+'_rays'] and r['final_slots'][key]==work[key+'_sample_slots'],
                'Detached continuation counters')
    for name,item in r['artifacts'].items():
        g.check(train/name,item)
    g.check(train/r['endpoint_relative'],r['endpoint_checkpoint'])
    g.check(train/'model-step150000.pth',r['kept']['150000'])
    return r


def replay_stream(f,arm,train):
    path=train/'ray-and-rng.sha256'
    n=f['work']['updates']
    require(path.stat().st_size==96*n,'Unexpected suffix ledger size')
    ledger=np.memmap(path,mode='r',dtype='u1',shape=(n,3,32))
    data=f['parents'][arm]
    original_order=Path(data['root'])/'composed-ray-order-1.npy'
    orders=[g.check(original_order,data['files'][original_order.name]),train/'composed-ray-order-1.npy']
    offset=0
    boundary=None
    for i,path in enumerate(orders):
        order=np.load(path,mmap_mode='r',allow_pickle=False)
        require(order.shape==(len(f['splits']['train'])*1080**2,) and order.dtype==np.dtype('<i4'),
                'Ray order inventory differs')
        cursor=512*p.START if i==0 else 0
        while offset<n:
            # Native training takes the current chunk, advances the cursor,
            # and shuffles if fewer than two full chunks remain.
            require(cursor+512<=len(order),'Invalid recorded ray cursor')
            expected=hashlib.sha256(order[cursor:cursor+512]).digest()
            require(ledger[offset,0].tobytes()==expected,'Detached suffix ray digest')
            offset+=1
            cursor+=512
            if cursor+512>=len(order):
                boundary=offset if i==0 else boundary
                break
    require(offset==n and boundary is not None,'Incomplete suffix sampling audit')
    return ledger,boundary


def pair(f,args,root,write=True):
    witnesses=g.read(root/'successor.json')
    admission_record=g.read(root/'successor-admission.json')
    require(admission_record['witness']==g.item(root/'successor.json'),'Detached successor admission')
    streams=[]
    rows={}
    for arm in p.ARMS:
        train=root/arm/'train'
        r=completed(f,original.arm_args(args,arm),train)
        require(r['successor']==witnesses[arm],'Detached successor update')
        stream,boundary=replay_stream(f,arm,train)
        streams.append(stream)
        validation=original.lines(train/'validation.jsonl')
        require([v['step'] for v in validation]==list(range(p.START+5000,300001,5000)),'Validation cadence')
        rows[arm]=dict(validation=validation,witnesses=r['witnesses'],wall_seconds=r['wall_seconds'],
                       reshuffle_after_absolute_update=p.START+boundary,peak_gpu=r['peak_cuda_allocated_bytes'],
                       RNG_observations=r.get('occurrence_rng',[]),parent=r['restored'])
    changes={k:original.divergence(streams[0][:,i],streams[1][:,i])
             for i,k in enumerate(('rays','cpu_rng','cuda_rng'))}
    for item in changes.values():
        for key in ('first_update','last_update'):
            if item[key] is not None:
                item[key]+=p.START
    require(changes['rays']['first_update'] is None or
            changes['rays']['first_update']>min(v['reshuffle_after_absolute_update'] for v in rows.values()),
            'Ray parity lost before native reshuffle')
    result=dict(arms=rows,stream_comparison=changes)
    if write:
        g.write(root/'training-comparison.json',result)
    return result


def decision(geometry,material_to_arm,policy,diagonal,reference_floor):
    result={}
    for step in p.STEPS:
        subset={k.replace(str(step),'50000'):v for k,v in geometry.items() if str(step) in k}
        result[str(step)]=pilot.screen(subset,material_to_arm,policy,diagonal,reference_floor)
        row=result[str(step)]
        row['comparison']=f'I-A and T-A at {step}'
        a,b=(geometry[f'{arm}-{step}-shared'] for arm in p.ARMS)
        def tails(data,key):
            values=[data['cameras'][str(i)][key].get('percentiles',{}).get('p95') for i in original.pair.HELD]
            return statistics.median(values) if all(x is not None for x in values) else None
        row['held_own_support_p95_camera_medians']={}
        for key in ('signed_normal_angle','axial_absolute'):
            u,v=tails(a,key),tails(b,key)
            row['held_own_support_p95_camera_medians'][key]=[u,v]
            if u is not None and v is not None and v>(1+policy['screen']['tail_relative_harm'])*u:
                row['status']='harmful'
            if (u is None or v is None) and row['status']=='promising':
                row['status']='inconclusive'
    return dict(endpoint=300000,status=result['300000']['status'],by_step=result)


def panels(output,i,arm,step,ref,got,direction,signs,shape):
    pilot.comparison_frames(output,i,f'{arm}-{step}',ref,got,direction,signs,shape)


def figures(out,f):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for step in p.STEPS:
        for camera in (original.pair.HELD[0],original.pair.HELD[len(original.pair.HELD)//2]):
            fig,axes=plt.subplots(2,3,figsize=(9,6),layout='constrained')
            for row,arm in enumerate(p.ARMS):
                with np.load(out/f'{camera}-{arm}-{step}-panel.npz',allow_pickle=False) as z:
                    for axis,key,title,color,bounds in zip(axes[row],('support','angle','depth'),
                               ('Support','Normal error (°)','Axial depth error'),
                               ('viridis','magma','coolwarm'),((0,3),(0,45),(-.03,.03))):
                        im=axis.imshow(z[key],cmap=color,vmin=bounds[0],vmax=bounds[1])
                        axis.set_title(f'{arm} · {title}')
                        axis.set_axis_off()
                        if key!='support':
                            fig.colorbar(im,ax=axis,shrink=.65)
            fig.savefig(out/f'camera-{camera}-{step}-comparison.png',dpi=210)
            plt.close(fig)


def verify(f,args,root,*,destination=None):
    destination=root if destination is None else destination
    out=destination/'analysis'
    out.mkdir()
    result=pair(f,args,root,write=False)
    require(result==g.read(root/'training-comparison.json'),'Detached sampling audit')
    base=SimpleNamespace(ARMS=p.ARMS,STEPS=p.STEPS,context=p.pilot.context,PHASES=p.PHASES)
    meshes=bind_method(original.load_meshes,[
        ("receipt['checkpoint_loads']==3","receipt['checkpoint_loads']==2")],b=base)
    fn=bind_method(original.score_geometry,[
        ("f['material_to_arm']==material_to_arm=={'isotropic':'N-I','anisotropic':'N-A'}",
         "f['material_to_arm']==material_to_arm=={'anisotropic':['I-A','T-A']}"),
        ("name.endswith('-300000-shared')","name.endswith(('-150000-shared','-300000-shared'))"),
        ('        for name,(_,_,model) in models.items():',
         '        matched={}\n        for name,(_,_,model) in models.items():'),
        ('            row=pixel_metrics(target,cast(model,rays,o3d,threads),direction@p[2,:3],oriented.get(name))',
         "            got=cast(model,rays,o3d,threads)\n"
         "            axial=direction@p[2,:3]\n"
         "            row=pixel_metrics(target,got,axial,oriented.get(name))\n"
         "            arm,step,kind=name.rsplit('-',2)\n"
         "            if kind=='shared' and i in (pair.HELD[0],pair.HELD[len(pair.HELD)//2]):\n"
         "                panels(output,i,arm,step,target,got,axial,oriented.get(name),(pair.SIZE,pair.SIZE))\n"
         "            if kind=='shared' and i in pair.HELD:\n"
         "                matched.setdefault(step,{})[arm]=(got,oriented.get(name))"),
        ("            rays_used+=len(rays)\n    count=",
         "            rays_used+=len(rays)\n"
         "        for step,items in matched.items():\n"
         "            left,right=[items[arm] for arm in arms]\n"
         "            result.setdefault('shared_common_held',{}).setdefault(step,{})[str(i)]=common("
         "target,[left[0],right[0]],axial,[left[1],right[1]])\n    count="),
        ("    result['artifacts']=gate.manifest","    figures(output,f)\n    result['artifacts']=gate.manifest"),
    ],b=base,load_meshes=meshes,primary_decision=decision,panels=panels,figures=figures,arms=p.ARMS,common=pilot.pair_support)
    fn(dict(f,scoring=dict(f['scoring'],screen=f['screen'])),args,root,out,result,f['material_to_arm'],dent_threshold=.01)
    extras(f,root,out,destination)


def extras(f,root,out,destination):
    from experiments.sphere_native_continuation_tensor import analyze
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=g.read(out/'verification.json')
    control=f['baseline_archive']
    historical=g.read(g.check(Path(control['path']),control['identity']))
    require(historical['material_to_arm']==control['material_to_arm'],'Archived NeRO material identities differ')
    early=g.read(p.ROOT/'docs/results/anisotropic_geometry/native-pilot-v2-complete/metrics.json')
    curves={arm:{} for arm in (*p.ARMS,'Original NeRO')}
    for arm in curves:
        for step in (50000,*p.STEPS):
            rows=(historical if arm=='Original NeRO' else early if step==50000 else data)['geometry']
            tag=control['material_to_arm']['anisotropic'] if arm=='Original NeRO' else arm
            key=f'{tag}-{step}-shared'
            if key in rows and not rows[key].get('empty',False):
                q=rows[key]
                curves[arm][str(step)]=dict(surface=q['passes'][0]['whole']['E'],
                      fitting_visible=q['passes'][0]['fitting_visible']['E'],
                      IoU=q['support']['held']['IoU'],dent=q['inward_deformation']['extent']['all'],
                      lower_hemisphere_dent_count=q['inward_deformation']['lower_hemisphere_dent_count'],
                      signed_normal_angle_p95_camera_median=(statistics.median(numeric) if (numeric:=[
                          q['cameras'][str(i)]['signed_normal_angle']['percentiles']['p95'] for i in original.pair.HELD
                          if 'percentiles' in q['cameras'][str(i)]['signed_normal_angle']]) else None),
                      absolute_axial_p95_camera_median=(statistics.median(numeric) if (numeric:=[
                          q['cameras'][str(i)]['axial_absolute']['percentiles']['p95'] for i in original.pair.HELD
                          if 'percentiles' in q['cameras'][str(i)]['axial_absolute']]) else None),
                      orientation_qualification=q.get('normal_orientation'))
    g.write(out/'geometry-trajectories.json',curves)
    fig,axes=plt.subplots(1,3,figsize=(10,3.5),layout='constrained')
    for arm,series in curves.items():
        x=[int(step)/1000 for step in series]
        for ax,key,label in zip(axes,('surface','IoU','dent'),('Normalized surface distance','Held IoU','Inward area fraction')):
            ax.plot(x,[v[key]['fraction_of_support'] if key=='dent' else v[key] for v in series.values()],'-o',label=arm)
            ax.set(title=label,xlabel='Updates (thousands)')
    axes[0].legend(frameon=False)
    fig.savefig(out/'geometry-trajectories.png',dpi=220)
    plt.close(fig)
    tensors=analyze(f,root,out)
    g.write(out/'tensor-analysis.json',tensors)
    require(sum(q.stat().st_size for q in out.iterdir())<f['scoring']['output_bytes'],'Final scoring output cap')
    g.write(out/'final-manifest.json',g.manifest(out,out/'final-manifest.json'))
    (destination/'RESULTS.md').write_text(f"# Sphere V2 continuation\n\nFrozen 300k screen: **{data['primary']['status']}**.\n\n"
        "See analysis/verification.json for endpoint and sampling metrics, geometry-trajectories.json for "
        "the authenticated historical comparison, and tensor-analysis.json for latent diagnostics. "
        "Single-seed developmental evidence. Independent successor replays establish reproducible restoration "
        "under the witnessed conditions. Equivalence to an uninterrupted history remains untested.\n")
