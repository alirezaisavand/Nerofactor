"""Verify tensor pairing and compare saved physical maps and independent light renders."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from benchmarks import bell_tensor_gate16 as m
from benchmarks.bell_known_l2_v1 import route_plan,validate_map,verify_routes
from benchmarks.donut_heterogeneous_metrics_v1 import fitting_support
from benchmarks.donut_recovery_v1 import numeric
from benchmarks.neural_observation_e16 import compatibility
from experiments import analyze_bell_material_geometry_gate13 as physical
from experiments.analyze_bell_illumination_gate15 import broad_metrics,concatenate,training_history,FLOOR
from experiments.analyze_bell_material_geometry_gate13_v3 import endpoint_reader
from experiments.analyze_bell_relight_gate14 import score,LUMA
from experiments.bell_illumination_reference_gate15 import reference_view
from infrastructure.bell_orientation_replay_gate13 import OrientationReplay


def verify_training(f,args,p,batch,arm):
    root=batch/arm
    r=m.read(root/'recovery.json')
    work=f['arms'][arm]['work']
    m.require(r['protocol']==m.PROTOCOL and r['arm']==arm and r['commit']==args.commit
              and r['freeze_sha256']==args.freeze_sha256 and r['authorization_sha256']==args.authorization_sha256
              and r['status']=='complete' and r['scientific_work_complete'] and r['cleanup_verified']
              and r['optimizer_returns']==10000 and r['backend']==f['backend'] and r['counters']==work
              and r['effective_shader']==m.ACTIVE_SHADER and r['effective_regularization']=='legacy_scalar_energy_specular_white_no_surface_Q_v1'
              and r['policy']==f['policy'] and r['representation']==m.pair.d9.REPRESENTATION
              and r['paired_initial_gate']['passed'] and r['physical_tensor_admission']['passed']
              and r['historical_arm_initial_parity_verified'] and r['initial']==m.read(p[arm])
              and r['elapsed_seconds']<f['resources']['inner_seconds']
              and r['resources']['host_peak_RSS']<64*1024**3
              and r['storage_accounting']['peak_observed_bytes']<f['resources']['output_bytes_per_arm']
              and [x['step'] for x in r['saved_endpoints']]==m.STEPS,'Foreign or incomplete Gate 16 training')
    for name,identity in r['outputs'].items():
        m.check(root/name,identity)
    disk={x.relative_to(root).as_posix() for x in root.rglob('*') if x.is_file()}
    m.require(disk==set(r['outputs'])|{'progress.json','recovery.json'}
              and sorted(x.name for x in root.glob('checkpoint-*.pth'))==[f'checkpoint-{s:05d}.pth' for s in m.STEPS[1:]]
              and m.digest(root/'photometric-indices.u32le')==f['support']['photometric_index_sha256'],
              'Checkpoint/output or fitting-index inventory differs')
    h=training_history(root)
    audit=r['known_lighting_audit']
    verify_routes(audit['routes'],route_plan(work,True))
    m.require(audit['learned_module_calls']==0 and [a['step'] for a in audit['checkpoints']]==m.STEPS
              and len({a['state_sha256'] for a in audit['checkpoints']})==1
              and all(a['optimizer_light_parameters']==a['optimizer_light_states']==a['learned_light_gradients']==0
                      for a in audit['checkpoints'])
              and all(x['gradient_groups']['outer_light']==x['gradient_groups']['inner_light']==0
                      and np.isfinite([x[k] for k in ('lr','RGB_loss','material_prior','diffuse_white_prior','preclip_gradient_l2')]).all()
                      for x in h) and h[0]['parameter_displacement_L1']==0<h[1]['parameter_displacement_L1'],
              'Fitting history or frozen light differs')
    for name in ('sampling-tapes.jsonl','gaussian-tapes.jsonl'):
        m.require(len((root/name).read_text().splitlines())==10000,'Incomplete sampling witness')
    refs=p['prior']/'references'
    ref=numeric(refs/'camera-58.npz')
    ix=np.linspace(0,len(ref['pixels'])-1,24).astype(int)
    gate=numeric(root/'native-reference-gate.npz')
    np.testing.assert_array_equal(gate['pixel_indices'],ref['pixels'][ix])
    np.testing.assert_array_equal(np.stack([gate['coarse'],gate['reference']]),ref['components'][:,ix,0,2])
    replay=compatibility(gate['native_draws'],gate['reference'],abs(gate['reference']-gate['coarse']),
                         f['policy']['compatibility_absolute'],f['policy']['compatibility_relative'])
    m.require(replay['passed'] and r['native_reference_gate']['passed'],'Native directional reference gate differs')
    for step in m.STEPS:
        z=numeric(root/f'step-{step:05d}/illumination.npz')
        validate_map(z['linear_RGB'],z['known_linear_RGB'])
    return r,h


def compare_training(f,args,p,batch):
    all_results={arm:verify_training(f,args,p,batch,arm) for arm in m.ARMS}
    first,second=(batch/arm for arm in m.ARMS)
    for name in ('sampling-tapes.jsonl','gaussian-tapes.jsonl','photometric-indices.u32le'):
        m.require(m.item(first/name)==m.item(second/name),'Chart/Ambient sampling or fitting stream differs')
    h0,h1=(x[1] for x in all_results.values())
    m.require([x['lr'] for x in h0]==[x['lr'] for x in h1],'Chart/Ambient optimizer schedules differ')
    from benchmarks.donut_representation_gate5_v1 import compare_capture
    for kind,name in (('paired','paired-initial-gate.npz'),('physical','tensor-physical-admission.npz'),
                      ('native','native-reference-gate.npz')):
        compare_capture(kind,numeric(first/name),numeric(second/name))
    return all_results


def material_metrics(root,step,c,d,endpoint):
    archived,rgb,target,_,_=endpoint(root,step,c,d)
    a=numeric(root/f'step-{step:05d}/camera-{c}/materials.npz')
    val,_=physical.physical(a,d)
    val['orientation_receiving']=archived['orientation_degrees']
    np.testing.assert_allclose(val['Q_receiving'],archived['Q_relative'],atol=2e-12,rtol=0)
    mask=a['hit_mask']
    val.update(RGB_squared=((rgb-target)**2).mean(-1),RGB_reference_squared=(target**2).mean(-1),
               diffuse_squared=((a['linear_diffuse'][mask]-d['linear_components'][:,0])**2).mean(-1),
               specular_squared=((a['linear_specular'][mask]-d['linear_components'][:,1])**2).mean(-1))
    return val,a


def held_cohorts(data):
    for d in data.values():
        luma=d['linear_components'][:,1]@LUMA
        d['highlight_mask']=luma>=np.quantile(luma,.9)
    groups={}
    for c in m.HELD:
        d=data[c]
        count,bright=fitting_support(data,c,fitting_cameras=list(map(int,m.g15.parent.split()['train'])))
        weak=m.g15.parent.old.gap(d['widths_major_minor'])<.1
        groups[c]=dict(all=np.ones(len(weak),bool),near_isotropic=weak,grazing=(d['normals']*d['outgoing']).sum(1)<.1,
                       no_fitting_view=count==0,one_fitting_view=count==1,multiple_fitting_views=count>=2,
                       no_nearby_highlight=bright==0,own_highlight=d['highlight_mask'],
                       covered_without_nearby_highlight=(count>0)&(bright==0))
    return groups


def rendering_metrics(batch,p,data,refs,old_held,groups):
    result={}
    for light,roles in m.ROLES.items():
        stacks={}; views={}
        for c in m.HELD:
            d=data[c]; pix=d['pixel_indices']
            z=numeric(batch/'held'/f'{light}-camera-{c}.npz')
            np.testing.assert_array_equal(z['pixels'],pix)
            by_arm={a:z['components'][:,:,i] for i,a in enumerate(roles)}
            if light=='L1':
                pt,archived=m.archived_l1_held(p,old_held,c)
                np.testing.assert_array_equal(pt,pix)
                by_arm.update(archived)
                truth=reference_view(refs,d,c)['components'][:,:,0]
            else:
                truth=by_arm.pop('truth')
            views[str(c)]={}
            for arm,render in by_arm.items():
                stacks.setdefault(arm,[]).append((truth,render))
                views[str(c)][arm]=rgb_metrics(truth,render,groups[c]['all'])
        masks={key:np.concatenate([groups[c][key] for c in m.HELD]) for key in groups[m.HELD[0]]}
        pooled={}
        for arm,items in stacks.items():
            truth,render=[np.concatenate(x,axis=1) for x in zip(*items)]
            pooled[arm]={key:rgb_metrics(truth,render,keep) for key,keep in masks.items()}
        result[light]=dict(pooled=pooled,by_camera=views)
    return result


def rgb_metrics(truth,render,keep):
    delta=render-truth
    return {name:score(truth[1,:,i],render[1,:,i],keep,delta[1,:,i]-delta[0,:,i])
            for i,name in enumerate(m.g15.relight.COMPONENTS)}


def analyze(f,args,p,batch):
    receipts=compare_training(f,args,p,batch)
    refs,_,old_held=m.archives(f,p)
    _,data=m.g15.parent.dataset(f,p,'oracle')
    m.directional_data(data,refs)
    cohorts=held_cohorts(data)
    replay=OrientationReplay()
    endpoint=endpoint_reader(replay)
    split=m.g15.parent.split()
    output=batch/'analysis'
    output.mkdir()
    metrics={}
    bands={}
    endpoint_by_camera={}
    for step in m.STEPS:
        groups={a:{k:[] for k in ('fitting','validation','held')} for a in m.ARMS}
        by_camera={}
        for c,d in data.items():
            category='fitting' if str(c) in split['train'] else 'held' if c in m.HELD else 'validation'
            values,maps={},{}
            for arm in m.ARMS:
                values[arm],maps[arm]=material_metrics(batch/arm,step,c,d,endpoint)
            if step==0:
                a,b=maps.values()
                mask=a['hit_mask']
                for name,atol in (('kd',0),('metallic',0),('Q_tensor_direct',m.pair.d9.REPRESENTATION['initial_Q_atol']),
                                  ('linear_rgb',m.pair.d9.REPRESENTATION['initial_RGB_atol'])):
                    np.testing.assert_allclose(a[name][mask],b[name][mask],atol=atol,rtol=0)
            match=np.logical_and.reduce([v['orientation_eligible'] for v in values.values()])
            for arm,v in values.items():
                v.update(orientation_common_eligible=match,orientation_common_degrees=v['orientation_receiving'])
                groups[arm][category].append(v)
            if category=='held':
                by_camera[c]=values
        metrics[str(step)]={arm:{k:broad_metrics(concatenate(group)) for k,group in v.items()} for arm,v in groups.items()}
        if step==10000:
            endpoint_by_camera={str(c):{arm:broad_metrics(v) for arm,v in values.items()}
                                for c,values in by_camera.items()}
            for arm in m.ARMS:
                vals=concatenate([by_camera[c][arm] for c in m.HELD])
                bands[arm]={name:physical.summarize(vals,np.concatenate([cohorts[c][name] for c in m.HELD]))
                            for name in cohorts[m.HELD[0]]}
    gate15=m.read(p['gate15']/'analysis/summary.json')
    r=rendering_metrics(batch,p,data,refs,old_held,cohorts)
    histories={a:v[1] for a,v in receipts.items()}
    summary=dict(status='verified_complete',protocol=m.PROTOCOL,primary_step=10000,
                matched_pair=metrics,held_physical_cohorts=bands,held_physical_by_camera=endpoint_by_camera,independent_rendering=r,
                archived_K1_physical={step:{name:record['held_out'] for name,record in row.items()}
                                     for step,row in gate15['metrics'].items()},
                orientation_replay=replay.report(),support=f['support'],
                elapsed_seconds={a:v[0]['elapsed_seconds'] for a,v in receipts.items()},
                above_floor_loss={a:float(np.mean([x['RGB_loss']-FLOOR for x in h[-100:]])) for a,h in histories.items()},
                third_light_seen_during_training=False,
                held_undefined_foreground=sum(int(data[c]['hit_mask'].sum()-len(data[c]['pixel_indices'])) for c in m.HELD))
    m.write(output/'summary.json',summary)
    figures(output,summary,histories)
    m.write(output/'artifact-manifest.json',dict(commit=args.commit,freeze_sha256=args.freeze_sha256,
                authorization_sha256=args.authorization_sha256,offline_L1_admission=f['offline_admission'],
                gate15_results=f['gate15_results'],held_receipt=m.item(batch/'held/receipt.json'),
                native={arm:m.item(batch/arm/'recovery.json') for arm in m.ARMS},
                outputs={x.name:m.item(x) for x in sorted(output.iterdir())}))
    m.require(sum(x.stat().st_size for x in batch.rglob('*') if x.is_file())<f['resources']['batch_output_bytes'],
              'Gate 16 whole output cap reached')


def figures(output,summary,histories):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,3,figsize=(11,3.4),constrained_layout=True)
    for arm,history in histories.items():
        chunks=np.array_split(np.array([x['RGB_loss']-FLOOR for x in history]),50)
        ax[0].plot(np.arange(200,10001,200),[x.mean() for x in chunks],label=arm)
        for axis,key in zip(ax[1:],('median','p95')):
            axis.plot(m.STEPS,[summary['matched_pair'][str(s)][arm]['held']['Q_receiving'][key]
                               for s in m.STEPS],marker='o',label=arm)
    for axis,title in zip(ax,('Training RGB loss above floor','Held median relative Q error','Held p95 relative Q error')):
        axis.set(title=title,xlabel='Completed updates');axis.grid(alpha=.2);axis.legend(fontsize=8)
    fig.savefig(output/'trajectories.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.2),constrained_layout=True)
    for axis,(light,rows) in zip(axes,summary['independent_rendering'].items()):
        names=(*m.CONTROLS,*m.ARMS)
        axis.barh(names,[rows['pooled'][a]['all']['RGB']['rmse'] for a in names])
        axis.set(title='L1 fitting light' if light=='L1' else 'Unseen third light',xlabel='Held linear RGB RMSE')
    fig.savefig(output/'held-lights.pdf');plt.close(fig)


def main():
    import argparse

    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('preflight',*m.PHASES,*(f'verify-{x}' for x in m.PHASES),'analyze'))
    for flag in ('commit','freeze-sha256','authorization-sha256'):
        cli.add_argument('--'+flag,required=True)
    cli.add_argument('--authorization',type=Path)
    args=cli.parse_args()
    args.freeze=m.ROOT/m.FREEZE
    f=m.freeze(args.freeze,args.freeze_sha256)
    batch=Path(f['host_output'])
    native=args.phase in m.PHASES
    preflight=args.phase=='preflight'
    args.authorization=args.authorization if preflight else (Path('/authorization.json') if native else batch/'authorization.json')
    m.require(args.authorization is not None and len(args.commit)==40
              and m.digest(args.authorization)==args.authorization_sha256
              and m.read(args.authorization)==m.authorization(f,args.commit,args.freeze_sha256),
              'Exact separate Gate 16 approval required')
    p=m.paths(f,native=native)
    if preflight:
        m.require(not batch.exists() and batch.parent.is_dir(),'Fresh Gate 16 output required')
        _,controls,held=m.archives(f,p)
        m.g15.parent.admit(p)
        for camera in m.HELD:
            m.archived_l1_held(p,held,camera)
            rel=f'step-10000/camera-{camera}/materials.npz'
            for root,inventory in controls.values():
                m.check(root/rel,inventory[rel])
        print(batch,f['image'],sep='\n')
        for key,path in p.items():
            print(str(path)+'\t/inputs/'+key)
        return
    if native:
        if args.phase=='held':
            from experiments.bell_tensor_held_gate16 import execute
        else:
            from experiments.train_bell_tensor_gate16 import train as execute
        execute(f,args,p)
        return
    m.require(m.digest(batch/'freeze.json')==args.freeze_sha256
              and (batch/'image-id.txt').read_text().strip()==f['image'],'Foreign Gate 16 batch')
    phases=m.PHASES if args.phase=='analyze' else (args.phase[7:],)
    for phase in phases:
        m.require((batch/f'{phase}-exit-code.txt').read_text().strip()=='0'
                  and (batch/f'{phase}-container-absent.txt').read_text().strip()=='absent',
                  'Incomplete owned phase cleanup or exit')
    if args.phase=='analyze':
        analyze(f,args,p,batch)
    elif args.phase=='verify-held':
        from experiments.bell_tensor_held_gate16 import verify
        verify(f,args,p,batch)
    elif args.phase=='verify-Final-Ambient':
        compare_training(f,args,p,batch)
    else:
        verify_training(f,args,p,batch,'Final-Chart')
    print(f'Gate 16 {args.phase} completed')


if __name__=='__main__':
    import signal
    from experiments.donut_reconstructed_geometry_v1 import interrupted
    signal.signal(signal.SIGTERM,interrupted)
    main()
