"""Probe admission, exact paired verification and fixed-50k geometry reporting."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmarks import sphere_native_pilot as p
from experiments import score_sphere_nero as baseline
from infrastructure.signatures import require

g = p.gate


def completed_training(f,args,root):
    from experiments.sphere_nero import ACCESS
    from scientific_variants.geometry_tensor_ide_v1 import bind_method

    fn=bind_method(g.completed_training,[
        ("a['adam_returns']==STEP and a['validation_calls']==60","a['adam_returns']==f['endpoint'] and a['validation_calls']==10"),
        ("a['periodic_saves']==300","a['periodic_saves']==50"),
        ("a['last_validation']['step']==STEP","a['last_validation']['step']==f['endpoint']"),
        ("a['last_validation']['camera']=='58'","a['last_validation']['camera']=='5'"),
        ('workspace/data/model/bell_shape/model.pth','workspace/data/model/sphere_'+args.arm+'/model.pth'),
        ("a['data_access']=={role:{key:n for key in ('rgb','K','pose')}\n"
         "                                   for role,n in (('train',122),('validation',1))}","a['data_access']==ACCESS"),
    ], context=p.context, ACCESS=ACCESS, KEEP=(1000,))
    row=fn(f,args,root)
    side=g.read(g.check(root/'continuation.json',row['continuation']))
    comp=side['ray_order']
    require(side['next_iteration']==p.ENDPOINT and side['ray_cursor']==p.ENDPOINT*512
            and side['scheduler']['end_iter']==f['scheduler_horizon']
            and side['checkpoint']==row['endpoint_checkpoint']
            and row['scheduler']==side['scheduler'] and row['optimizer_appearance']['active']>2,
            'Detached resumable native endpoint')
    g.check(root/'continuation-rng.npz',side['rng'])
    g.check(root/'composed-ray-order-1.npy',comp)
    return row


def admission_metrics(limits,r,ref):
    """Apply the original scalar, transfer and runtime criteria."""
    def qualifies(row,minimum):
        n=row['groups']
        return n>=minimum and 100*(row['wrong']['I-A']-row['wrong']['T-A'])>=n*limits['required_improvement_pp']

    comp=r['composite']
    ratios={k:v['median']/r['timing']['N']['median'] for k,v in r['timing'].items() if k!='N'}
    checks=dict(cpu_shared=qualifies(ref['pooled']['profiled'],limits['minimum_profile_groups']),
                cpu_RGB=ref['held_rgb_rmse']['T-A']<=limits['maximum_rgb_ratio']*ref['held_rgb_rmse']['I-A'],
                native_shared=all(qualifies(comp['metrics'][k]['profiled'],limits['minimum_resolved'])
                                  for k in ('total','specular')),
                native_fixed_nonharm=all(v['fixed']['groups']>=limits['minimum_resolved'] and
                                     v['fixed']['wrong']['T-A']<=v['fixed']['wrong']['I-A']
                                     for v in comp['metrics'].values()),
                native_RGB=comp['held_rgb_rmse']['T-A']<=limits['maximum_rgb_ratio']*comp['held_rgb_rmse']['I-A'],
                runtime=all(x<=limits['benchmark_ratio'] for x in ratios.values()))
    return checks,ratios


def admission(f,args,root):
    prior=root/'probe'/'native'
    receipt=prior/'evaluation.json'
    r=g.read(receipt)
    expected=p.context(f,args,'native')
    require(all(r.get(k)==v for k,v in expected.items()) and
            (r['status'],r['cleanup_verified'],r['checkpoint_loads'])==('complete',True,0)
            and (root/'probe/native-container-absent.txt').read_text().strip()=='absent'
            and (root/'probe/native-exit-code.txt').read_text().strip()=='0'
            and r['native_calls']<=f['probe']['native_calls'] and r['native_sample_slots']<=f['probe']['native_sample_slots'],
            'Detached native transfer evidence')
    for key, item in r['artifacts'].items():
        g.check(prior/key,item)
    limits=f['probe']
    saved=f['probe_reference']
    ref=g.read(g.check(Path(saved['output'])/'evaluation.json',saved['files']['evaluation.json']))

    checks,ratios=admission_metrics(limits,r,ref)
    comp=r['composite']
    decision=dict(**p.context(f,args,'admission'),ready=all(checks.values()),checks=checks,
                  step_time_ratios=ratios, CPU_profile=ref['pooled'], GPU_profile=comp['metrics'],
                  receipt=g.item(receipt))
    g.write(root/'pilot-admission.json',decision)
    lines=['# Native V2 admission','',
           f"Admission to the two 50k arms: **{'passed' if decision['ready'] else 'screened out'}**.",'',
           '| Check | Result |','|---|---|']
    lines.extend(f"| {key} | {'pass' if ok else 'fail'} |" for key,ok in checks.items())
    lines.extend(('',f"Matched backward/render time ratios versus original N: I-A {ratios['I-A']:.3f}×, "
                  f"T-A {ratios['T-A']:.3f}×.",
                  'Comparison denominators, gain/width spectra and raw native compositing captures are in the probe receipt.'))
    (root/'PROBE.md').write_text('\n'.join(lines)+'\n')
    print('ready' if decision['ready'] else 'screened-out')


def pairing(f,args,root):
    from scientific_variants.geometry_tensor_ide_v1 import bind_method

    parent=SimpleNamespace(ARMS=p.ARMS,completed_training=completed_training)
    fn=bind_method(baseline.compare_pair,[
        ('300001','(f[\'endpoint\']+1)'),
        ("observations['N-I']['initializer']==observations['N-A']['initializer']",
         "observations['I-A']['initializer']==observations['T-A']['initializer']"),
    ],b=parent)
    recipe={k:v for k,v in f.items() if k!='discovery_initializer'}
    result=fn(recipe,args,root,write=False)
    require(result['stream_comparison']['rays']['differing_updates']==0,'Different main ray index streams')
    return result


def pair(f,args,root):
    result=pairing(f,args,root)
    g.write(root/'training-comparison.json',result)


def meshes(f,args,root):
    from scientific_variants.geometry_tensor_ide_v1 import bind_method

    parent=SimpleNamespace(ARMS=p.ARMS,STEPS=(p.ENDPOINT,),context=p.context)
    fn=bind_method(baseline.load_meshes,[
        ("receipt['checkpoint_loads']==3","receipt['checkpoint_loads']==1"),
        ("trained['endpoint_checkpoint'] if step==300000","trained['endpoint_checkpoint'] if step==f['endpoint']"),
        ("trained['endpoint_network_sha256'] if step==300000","trained['endpoint_network_sha256'] if step==f['endpoint']"),
    ],b=parent)
    return fn(f,args,root)


def screen(geometry,material_to_arm,policy,diagonal,reference_floor):
    """Screening interpretation at the one predeclared shared-policy endpoint."""
    i,t=(geometry[f'{a}-{p.ENDPOINT}-shared'] for a in p.ARMS)
    if i['empty'] or t['empty']:
        return dict(status='harmful' if t['empty'] and not i['empty'] else 'inconclusive',
                    reason='empty shared-policy endpoint')
    a,b=(np.array([x['whole']['E'] for x in item['passes']]) for item in (i,t))
    repeat=float(np.abs(np.diff(a)).sum()+np.abs(np.diff(b)).sum())
    eps=policy['screen']
    margin=max(repeat,2*eps['distance_floor']/diagonal,eps['relative_error']*float(a[0]))
    delta=float(b[0]-a[0])
    iou=t['support']['held']['IoU']-i['support']['held']['IoU']
    dent=(t['inward_deformation']['extent']['all']['fraction_of_support']
          -i['inward_deformation']['extent']['all']['fraction_of_support'])
    harmful=delta>margin or iou<-eps['silhouette_floor'] or dent>eps['dent_area']
    useful=delta<-margin or dent<-eps['dent_area']
    return dict(status='harmful' if harmful else 'promising' if useful else 'inconclusive',
                surface_delta=delta,surface_margin=margin,repeat_allowance=repeat,held_IoU_delta=iou,
                inward_area_delta=dent,comparison='I-A and T-A at 50k; 150k/300k relevance unresolved')


def comparison_frames(output,i,arm,ref,got,direction,signs,shape):
    depth,normals,_=ref
    actual,native,ids=got
    joint=np.isfinite(depth)&np.isfinite(actual)
    angles=np.full(len(depth),np.nan,np.float32)
    error=np.full(len(depth),np.nan,np.float32)
    if joint.any():
        dots=(normals[joint]*native[joint]).sum(1)
        sign=signs[ids[joint]] if signs is not None else np.ones(len(dots))
        dots=np.where(sign!=0,np.clip(dots*sign,-1,1),np.nan)
        angles[joint]=np.rad2deg(np.arccos(dots))
        error[joint]=(actual[joint]-depth[joint])*direction[joint]
    np.savez_compressed(output/f'{i}-{arm}-panel.npz',angle=angles.reshape(shape),depth=error.reshape(shape),
                      support=np.isfinite(depth).reshape(shape).astype('u1')+2*np.isfinite(actual).reshape(shape))


def pair_support(ref, arms, axial, orientation):
    depth, normal, _ = ref
    keep = np.isfinite(depth)
    common = keep & np.isfinite(arms[0][0]) & np.isfinite(arms[1][0])
    retained = np.flatnonzero(common)
    signs = [np.zeros(len(retained)) if direction is None else direction[arm[2][common]]
             for direction,arm in zip(orientation,arms)]
    both = (signs[0]!=0)&(signs[1]!=0)
    out=dict(reference=int(keep.sum()),paired=len(retained),normal_pairs=int(both.sum()),arms={})
    for name,arm,sign in zip(p.ARMS,arms,signs):
        dot = (np.sum(normal[retained[both]]*arm[1][retained[both]],axis=1)*sign[both]
               if both.any() else np.empty(0))
        delta = (arm[0][common]-depth[common])*axial[common]
        out['arms'][name]=dict(depth=baseline.stats(abs(delta)),
                               angle=baseline.stats(np.rad2deg(np.arccos(np.clip(dot,-1,1)))))
    return out


def figures(output,f):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    for i in [baseline.pair.HELD[0],baseline.pair.HELD[len(baseline.pair.HELD)//2]]:
        fig, ax=plt.subplots(2,3,figsize=(9,6),layout='constrained')
        for row,arm in enumerate(p.ARMS):
            with np.load(output/f'{i}-{arm}-panel.npz',allow_pickle=False) as z:
                channels=tuple(z[k] for k in ('support','angle','depth'))
            for j,(label,cmap,lim) in enumerate((('Support','viridis',(0,3)),('Normal angle (°)','magma',(0,45)),
                                                ('Signed axial depth','coolwarm',(-.03,.03)))):
                a=ax[row,j]
                im=a.imshow(channels[j],cmap=cmap,vmin=lim[0],vmax=lim[1])
                a.set_title(f'{arm} · {label}')
                a.set_axis_off()
                if j:
                    fig.colorbar(im,ax=a,shrink=.68)
            ax[row,0].text(.01,.02,'miss · ref only · predicted only · common',
                           transform=ax[row,0].transAxes,fontsize=6,color='white')
        fig.savefig(output/f'camera-{i}-held-comparison.png',dpi=210)
        plt.close(fig)


def verify(f,args,root):
    from scientific_variants.geometry_tensor_ide_v1 import bind_method

    output=root/'analysis'
    output.mkdir()
    result=pairing(f,args,root)
    require(result==g.read(root/'training-comparison.json'),'Detached prior pairing')
    result['probe_admission']=g.item(root/'pilot-admission.json')
    parent=SimpleNamespace(PHASES=p.PHASES)
    scoring=dict(f['scoring'],screen=f['screen'])
    fn=bind_method(baseline.score_geometry,[
        ("f['material_to_arm']==material_to_arm=={'isotropic':'N-I','anisotropic':'N-A'}",
         "f['material_to_arm']==material_to_arm=={'anisotropic':['I-A','T-A']}"),
        ("name.endswith('-300000-shared')","name.endswith('-50000-shared')"),
        ('        for name,(_,_,model) in models.items():',
         '        matched=[]\n        for name,(_,_,model) in models.items():'),
        ('            row=pixel_metrics(target,cast(model,rays,o3d,threads),direction@p[2,:3],oriented.get(name))',
         "            other=cast(model,rays,o3d,threads)\n"
         "            axial=direction@p[2,:3]\n"
         "            row=pixel_metrics(target,other,axial,oriented.get(name))\n"
         "            if name.endswith('-shared') and i in (pair.HELD[0],pair.HELD[len(pair.HELD)//2]):\n"
         "                panels(output,i,name.rsplit('-',2)[0],target,other,axial,oriented.get(name),(pair.SIZE,pair.SIZE))\n"
         "            if name.endswith('-shared') and i in pair.HELD:\n"
         "                matched.append((other,oriented.get(name)))"),
        ("            rays_used+=len(rays)\n    count=",
         "            rays_used+=len(rays)\n"
         "        if matched:\n"
         "            result.setdefault('shared_common_held',{})[str(i)]=common_support("
         "target,[x[0] for x in matched],axial,[x[1] for x in matched])\n    count="),
        ("    result['artifacts']=gate.manifest", "    figures(output,f)\n    result['artifacts']=gate.manifest"),
    ],b=parent,load_meshes=meshes,primary_decision=screen,panels=comparison_frames,figures=figures,common_support=pair_support)
    fn(dict(f,scoring=scoring),args,root,output,result,f['material_to_arm'],dent_threshold=.01)
    scored=g.read(output/'verification.json')
    decision=scored['primary']
    summary=(
        '# Sphere V2 matched 50k pilot\n\n'
        f'The fixed shared-policy screen classified the pair as **{decision["status"]}**. '
        'This seed and endpoint measure early geometry. Historical localized deformation became visible by 150k. '
        'The batch authorizes no continuation.\n\n'
        f'Both arms used seed {f["seed"]}, 50,000 updates and the 300,000-step scheduler horizon. '
        'Both used the same authenticated anisotropic Sphere RGB and calibration. '
        'T-A enables the trace-free tensor component.\n\n'
        'The verification JSON contains geometry, support, orientation, surface distance, inward-deformation, '
        'validation, work and resource metrics. The native probe receipt contains the paired compositor and runtime evidence.\n'
    )
    (root/'RESULTS.md').write_text(summary)
