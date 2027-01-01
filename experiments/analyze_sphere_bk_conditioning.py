"""Verify the fixed-field success gate and score the matched B-K spectral history."""
from pathlib import Path
from types import FunctionType
import json

import numpy as np

from experiments import sphere_bk_conditioning as p
from experiments import analyze_sphere_bk_width_mechanism as w
from experiments import analyze_sphere_stage2_identifiability as metrics
from infrastructure.signatures import require

g=p.g


def phase(f,args,root,name):
    folder=root/name
    metrics.completed(root,name)
    r=g.read(folder/'receipt.json')
    require(all(r.get(k)==v for k,v in p.identity(args).items()) and r['phase']==name
            and r['status']=='complete' and r['optimizer_updates']==r['checkpoint_reads']==0,
            'Detached phase completion')
    require(set(r['outputs'])=={x.relative_to(folder).as_posix() for x in folder.rglob('*.npz')},
            'Unexpected phase artifact inventory')
    for rel,item in r['outputs'].items():
        g.check(folder/rel,item)
    require(all(0<=v<=p.WORK[name][k] for k,v in r['counters'].items()),'Native phase ceiling differs')
    return folder,r


def replay(folder,receipt,name,pixels):
    entry=receipt['cases'][name]
    captures=[p.numeric(g.check(folder/key,receipt['outputs'][key])) for key in entry['paths']]
    state,gates=p.q.replay(pixels,captures)
    saved=p.numeric(g.check(folder/f'states/{name}.npz',receipt['outputs'][f'states/{name}.npz']))
    for k,value in state.items(): np.testing.assert_array_equal(value,saved[k])
    metrics.compare_nested(entry['gates'],gates)
    work=sum(8*len(z['rows'])*(int(z['end'])-int(z['begin'])) for z in captures)
    return state,work


def loss_estimates(state,target):
    reps=np.concatenate((state['coarse_replicates'],state['fine_replicates']))
    actual=w.charbonnier(state['components'][1,:,0,2],target)
    return actual,w.charbonnier(reps[:,:,0,2],target)


def escape_statistics(field,original,scaled,states,rgb,target):
    # Paired ordering is baseline, original pre-bound step, physical step.
    independent,reps=zip(*(loss_estimates(state,target) for state in states))
    delta=np.stack(independent)-independent[0]
    witnesses=np.stack(reps)-reps[0]
    tape=w.charbonnier(rgb,target)
    tape_delta=tape-tape[:,0:1]
    observed=tape_delta.mean(0)
    blocks=np.stack([(tape_delta.sum(0)-tape_delta[lo:lo+p.width.BLOCK].sum(0))/(p.width.DRAWS-p.width.BLOCK)
                     for lo in range(0,p.width.DRAWS,p.width.BLOCK)])
    pooled=w.interval(observed,blocks,True)
    old_motion=original-field['widths_major_minor'][:,0]
    new_motion=scaled-field['widths_major_minor'][:,0]
    worst=float((witnesses[2]-witnesses[1]).mean(-1).max())
    worst_baseline=float(witnesses[2].mean(-1).max())
    admitted=bool(abs(old_motion).max()<=p.spectral.CAP*.01
                  and np.max(abs(new_motion))<=p.spectral.CAP+1e-14
                  and worst<0 and worst_baseline<0
                  and pooled['high'][2]<=p.intervention()['native_nonharm_upper'])
    return dict(admitted=admitted,labels=['baseline','pre-bound','physical'],
                old_displacement=old_motion.tolist(),physical_displacement=new_motion.tolist(),
                independent_loss=np.stack(independent).tolist(),
                independent_pooled_loss=np.stack(independent).mean(-1).tolist(),
                independent_pooled_changes=delta.mean(-1).tolist(),worst_scramble_physical_minus_pre_bound=worst,
                worst_scramble_physical_minus_baseline=worst_baseline,
                native_pooled_changes=pooled,native_point_changes=w.interval(observed,blocks,False))


def verify_escape(f,args,root):
    folder,r=phase(f,args,root,'escape')
    view,fields,target,_,_=p.load_field(f)
    original,scaled,z,J=p.target_widths(f,fields[1])
    captured=p.numeric(folder/'original_widths.npz')
    np.testing.assert_array_equal(captured['widths'],original)
    np.testing.assert_array_equal(captured['pixels'],view['pixel_indices'])
    with p.width.precise_quadrature():
        state,directions=replay(folder,r,'original-step',view['pixel_indices'])
    b=f['escape']; archive=Path(b['root'])
    original_states=[p.numeric(g.check(archive/name,b['files'][name])) for name in
                     ('independent/4000-0.npz','independent/4000-1.npz')]
    for source in original_states: np.testing.assert_array_equal(source['pixels'],view['pixel_indices'])
    values=[]
    for lo in range(0,p.width.DRAWS,p.width.BLOCK):
        name=f'native/4000-{lo:04}.npz'
        old=p.numeric(g.check(archive/name,b['files'][name]))
        new=p.numeric(folder/f'native-{lo:04}.npz')
        np.testing.assert_array_equal(old['indices'],new['indices'])
        require(new['rgb'].shape==(p.width.BLOCK,32,3),'Detached replayed native observations')
        values.append(np.stack((old['rgb'][:,0],new['rgb'],old['rgb'][:,1]),axis=1))
    require(r['counters']==dict(directions=directions,light_direction_slots=directions,native_calls=p.width.DRAWS,
            native_shadow_slots=p.width.DRAWS*32*1536,predictors=0),'Escape work differs')
    result=escape_statistics(fields[1],original,scaled,[original_states[0],state,original_states[1]],
                             np.concatenate(values).astype('f8'),target)
    g.write(root/'escape-verification.json',dict(p.identity(args),**result,prebound=z.tolist(),bound_derivative=J.tolist(),
            prebound_after_original=p.spectral.encode_width(original).tolist(),
            prebound_after_physical=p.spectral.encode_width(scaled).tolist(),
            receipt=g.item(folder/'receipt.json'),pixels=view['pixel_indices'].tolist()))
    return result


def verify_training(f,args,root):
    from experiments import train_sphere_stage2_identifiability as base
    from types import SimpleNamespace
    def training_binding(frozen,arguments,arm,data,compatibility):
        require(arm==p.ARM,'Foreign spectral arm')
        return p.bound_training(frozen,arguments,data,compatibility)

    verify=FunctionType(metrics.verify_training.__code__,
        dict(metrics.verify_training.__globals__,context=p.identity,training_plan=training_binding,
             plan=SimpleNamespace(ARMS={p.ARM:('beckmann','fixed')}),training=base))
    # Preserve inherited data/compatibility directory layout for the receipt checker.
    r=verify(f,args,root,p.ARM)
    directory=root/p.ARM/metrics.m.ARM
    baseline=Path(f['baseline']['root'])/'B-K'/metrics.m.ARM
    for key in ('photometric-indices.u32le','sampling-tapes.jsonl','gaussian-tapes.jsonl'):
        item=f['baseline']['training_outputs'][key]
        g.check(baseline/key,item)
        require(r['outputs'][key]==item,'Matched B-K random stream differs: '+key)
    require('upper_major_penalty' in r['optimization_terms'],'Missing spectral objective')
    rows=[json.loads(x) for x in (directory/'training.jsonl').read_text().splitlines()]
    require(rows[0]['upper_major_penalty']==0 and all(0<=x['upper_major_active']<=512
            and np.isfinite(x['upper_major_max']) and x['upper_major_penalty']>=0 for x in rows),
            'Invalid spectrum trajectory')
    publish=FunctionType(metrics.publish_endpoint.__code__,dict(metrics.publish_endpoint.__globals__,context=p.identity))
    publish(args,root,p.ARM,r)


def report(f,args,root):
    from unittest.mock import patch
    folder,r=phase(f,args,root,'held')
    aout=Path(f['panel']['archive']['hdr']['path']).parent
    seal=g.read(g.check(aout/'seal.json',f['panel']['archive']['reference_seal']))
    ar=Path(f['panel']['archive']['held_root'])
    baseline=Path(f['baseline']['root'])
    prior=g.read(g.check(baseline/'held/receipt.json',f['baseline']['held_receipt']))
    all_data={k:[] for k in ('B-K',p.ARM)}
    target=[];cyc=[];masks=[]
    work=0;points=0
    per_camera={}
    for camera in p.width.parent.pair.HELD:
        def archived(prefix):
            name=f'N-A/held/{prefix}-{camera}.npz'
            return p.numeric(g.check(ar/name,f['panel']['archive']['held_files'][name]))
        view=archived('view');ids=view['pixel_indices']
        t=archived('oracle')
        np.testing.assert_array_equal(t['pixels'],ids)
        target.append(t['components'][1])
        name=f'{camera}.npz'
        c=p.numeric(g.check(aout/'held-truth'/name,seal['held_numeric'][name]))
        iy=np.searchsorted(c['pixel_indices'],ids)
        np.testing.assert_array_equal(c['pixel_indices'][iy],ids)
        cyc.append(np.stack([c[route+'_components'][iy] for route in ('original','rotated')],axis=1))
        masks.append(c['original_foreground'][iy]&c['rotated_foreground'][iy])
        with patch.object(p.q,'MAX_LEVEL',21):
            new,n=replay(folder,r,str(camera),ids)
        work+=n;points+=len(ids)
        per_camera[str(camera)]={}
        for arm in all_data:
            if arm=='B-K':
                file=f'states/B-K-{camera}.npz'
                state=p.numeric(g.check(baseline/'held'/file,prior['outputs'][file]))
                file=f'material/B-K-{camera}.npz'
                fields=p.numeric(g.check(baseline/'held'/file,prior['outputs'][file]))
            else:
                state=new;fields=p.numeric(folder/f'material/{camera}.npz')
            np.testing.assert_array_equal(state['pixels'],ids)
            np.testing.assert_array_equal(fields['pixel_indices'],ids)
            image=state['components'][1]
            pred=np.concatenate((image[:,:1],image),axis=1)
            all_data[arm].append((metrics.physical(view,fields),pred))
        common=np.logical_and.reduce([data[-1][0]['eligible'] for data in all_data.values()])
        for arm,data in all_data.items():
            d,pred=data[-1]
            per_camera[str(camera)][arm]=dict(physical=metrics.physical_summary(d,common),
                rendering=metrics.compare_routes(pred,target[-1],cyc[-1],masks[-1]))
    require(r['counters']==dict(directions=work,light_direction_slots=2*work,predictors=points,
                               native_calls=0,native_shadow_slots=0),'Held work counters differ')
    physical={arm:{key:np.concatenate([d[key] for d,_ in data]) for key in data[0][0]} for arm,data in all_data.items()}
    eligible=np.logical_and.reduce([d['eligible'] for d in physical.values()])
    hdr=np.load(g.check(Path(f['panel']['archive']['hdr']['path']),f['panel']['archive']['hdr']['identity']),
                allow_pickle=False)
    output={}
    for arm,data in all_data.items():
        folder_train=(baseline if arm=='B-K' else root)/arm/metrics.m.ARM
        receipt_path=folder_train/'recovery.json'
        if arm=='B-K':
            g.check(receipt_path,f['baseline']['training_receipt'])
        receipt=g.read(receipt_path)
        for step in metrics.STEPS:
            for name in ('illumination.npz','camera-5/materials.npz','metrics.json'):
                key=f'step-{step:05d}/{name}'
                g.check(folder_train/key,receipt['outputs'][key])
        output[arm]=dict(physical=metrics.physical_summary(physical[arm],eligible),
             rendering=metrics.compare_routes(np.concatenate([image for _,image in data]),np.concatenate(target),
                        np.concatenate(cyc),np.concatenate(masks)),
             trajectory=metrics.trajectory(f,folder_train,hdr),
             seconds=receipt['elapsed_seconds'],resources=receipt['resources'],training=g.item(folder_train/'recovery.json'))
    rows=[json.loads(x) for x in (root/p.ARM/metrics.m.ARM/'training.jsonl').read_text().splitlines()]
    trajectory=[dict(step=i+1,**{k:rows[i][k] for k in ('upper_major_penalty','upper_major_mean','upper_major_max',
                                                  'upper_major_active','mx_mean','my_mean')})
                for i in [0,*range(99,10000,100)]]
    g.write(root/'summary.json',dict(p.identity(args),arms=output,per_camera=per_camera,common_points=points,
             cycles_common_points=int(np.concatenate(masks).sum()),held_counters=r['counters'],spectral_trajectory=trajectory,
             escape=g.item(root/'escape-verification.json')))
    metrics.plot(root,output)
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.1),layout='constrained')
    for arm,v in output.items():
        tr=v['trajectory']
        axes[0].plot([r['step'] for r in tr],
                     [r['physical']['major_saturated']/32 for r in tr],'-o',label=arm)
    axes[0].set(xlabel='Completed updates',ylabel='Major-saturated validation fraction')
    axes[0].legend(frameon=False)
    axes[1].plot([x['step'] for x in trajectory],[x['upper_major_active']/512 for x in trajectory],color='#306d86')
    axes[1].set(xlabel='Completed updates',ylabel='Fraction of training batch above spectral knee')
    fig.savefig(root/'saturation.png',dpi=210)
    plt.close(fig)
    lines=['# Sphere B-K spectral conditioning comparison','',
           f'The comparison uses {points:,} common held Oracle observations. Both histories use fixed HDR and 10,000 updates.',
           '', '| Arm | Q median / p95 / p99 | Major / minor median | Major saturation | Common orientation p95 | Original / novel HDR RMSE |',
           '|---|---:|---:|---:|---:|---:|']
    for arm,a in output.items():
        d=a['physical'];routes=a['rendering']['routes'];Q=d['relative_Q']
        lines.append(f"| {arm} | {Q['median']:.5f} / {Q['p95']:.5f} / {Q['p99']:.5f} | "
                     f"{d['major']['median']:.5f} / {d['minor']['median']:.5f} | {d['major_saturated']}/{points} | "
                     f"{d['common_orientation']['p95']} | {routes['original_vs_Beckmann']['RGB']['RMSE']:.5f} / "
                     f"{routes['novel_vs_Beckmann']['RGB']['RMSE']:.5f} |")
    base,penalty=output['B-K'],output[p.ARM]
    change=penalty['rendering']['routes']['novel_vs_Beckmann']['RGB']['RMSE']-base['rendering']['routes']['novel_vs_Beckmann']['RGB']['RMSE']
    qchange=penalty['physical']['relative_Q']['median']-base['physical']['relative_Q']['median']
    lines+=['',f'The penalty changes median relative Q by {qchange:+.6f} and novel-HDR RMSE by {change:+.6f}. '
            'This fixed-seed result jointly reflects the conditioning penalty and subsequent parameter adaptation.',
            '', '[Physical, scalar, component and compute metrics](summary.json) · [Trajectories and relighting](comparison.png) · [Saturation](saturation.png)']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    g.write(root/'verification.json',dict(p.identity(args),report=g.item(root/'REPORT.md'),summary=g.item(root/'summary.json'),
            figure=g.item(root/'comparison.png'),saturation_figure=g.item(root/'saturation.png'),
            held=g.item(folder/'receipt.json')))
