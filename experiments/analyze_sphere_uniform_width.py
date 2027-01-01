"""File-only paired training, convergence and material verification."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import sphere_uniform_width as p
from experiments.analyze_sphere_stage2_joint import component_errors
from infrastructure.signatures import require

g=p.g


def admitted(args,root,phase):
    p.metrics.completed(root,phase)
    folder=root/phase
    r=g.read(folder/'receipt.json')
    require(all(r[k]==v for k,v in p.identity(args).items()) and r['phase']==phase
            and r['status']=='complete' and r['checkpoint_reads']==0 and r['outputs']==p.scan(folder)
            and set(r['arms'])==set(p.uniform.ARMS),'Detached native phase receipt')
    return folder,r


def verify_train(f,args,root):
    folder,r=admitted(args,root,'train')
    records={}
    for arm in p.uniform.ARMS:
        for name,value in p.TRAIN_WORK.items():
            require(r['arms'][arm][name]==value,'Incorrect native training work')
        d=folder/arm
        rows=[json.loads(x) for x in (d/'training.jsonl').read_text().splitlines()]
        trajectory=g.read(d/'trajectory.json')
        require([x['step'] for x in rows]==list(range(1,p.uniform.STEPS+1))
                and tuple(x['step'] for x in trajectory)==p.uniform.VALIDATION_STEPS,'Invalid uniform trajectory')
        for key in ('widths','color','metallic'):
            np.testing.assert_array_equal(rows[-1][key],trajectory[-1][key])
        g.check(d/'photometric-indices.u32le',f['baseline']['training_outputs']['photometric-indices.u32le'])
        g.check(d/'gaussian-tapes.jsonl',f['baseline']['training_outputs']['gaussian-tapes.jsonl'])
        records[arm]=rows,trajectory
    a,b=(folder/name for name in p.uniform.ARMS)
    require(g.item(a/'sampling-tapes.jsonl')==g.item(b/'sampling-tapes.jsonl'),'Default CUDA sampling tapes differ')
    initial=[p.numeric(d/'validation-00000.npz')['rgb'] for d in (a,b)]
    np.testing.assert_allclose(*initial,atol=1e-6,rtol=0)
    start=[records[name][0][0]['gradient'] for name in p.uniform.ARMS]
    np.testing.assert_allclose(*start,atol=2e-7,rtol=2e-5)
    move=[records[name][0][1]['widths'] for name in p.uniform.ARMS]
    np.testing.assert_allclose(*move,atol=1e-9,rtol=0)
    endpoints=root/'endpoints'
    endpoints.mkdir()
    for arm,(rows,trajectory) in records.items():
        g.write(endpoints/f'{arm}.json',dict(p.identity(args),arm=arm,endpoint=trajectory[-1],
              training_receipt=g.item(folder/'receipt.json')))
    g.write(root/'training-verification.json',dict(p.identity(args),receipt=g.item(folder/'receipt.json'),
          endpoints={arm:g.item(endpoints/f'{arm}.json') for arm in records},
          initial_rgb_max_abs=float(np.max(abs(initial[0]-initial[1]))),
          initial_gradient_max_abs=float(np.max(abs(np.subtract(*start)))),
          first_nonzero_step_width_max_abs=float(np.max(abs(np.subtract(*move))))))


def report(f,args,root):
    folder,r=admitted(args,root,'held')
    coupled=g.read(root/'training-verification.json')
    require(all(coupled[k]==v for k,v in p.identity(args).items()),'Detached training verification')
    train_receipt=g.read(g.check(root/'train/receipt.json',coupled['receipt']))
    archive=Path(f['panel']['archive']['held_root'])
    output={}
    for arm in p.uniform.ARMS:
        run=r['arms'][arm]
        require(run['endpoint']==coupled['endpoints'][arm],'Unverified held endpoint')
        endpoint=g.read(g.check(root/'endpoints'/f'{arm}.json',run['endpoint']))['endpoint']
        collected=[]
        measured=0
        convergence=[]
        for c in p.width.parent.pair.HELD:
            def source(prefix):
                key=f'N-A/held/{prefix}-{c}.npz'
                return p.numeric(g.check(archive/key,f['panel']['archive']['held_files'][key]))
            view=source('view')
            target=source('oracle')
            np.testing.assert_array_equal(target['pixels'],view['pixel_indices'])
            entry=run['cases'][str(c)]
            ledgers=[p.numeric(g.check(folder/n,r['outputs'][n])) for n in entry['paths']]
            with patch.object(p.q,'MAX_LEVEL',f['held_max_level']):
                state,gates=p.q.replay(view['pixel_indices'],ledgers)
            p.metrics.compare_nested(entry['gates'],gates)
            convergence.extend(gate for group in gates for gate in group)
            state_path=f'{arm}/states/{c}.npz'
            saved=p.numeric(g.check(folder/state_path,r['outputs'][state_path]))
            for key,value in state.items():
                np.testing.assert_array_equal(value,saved[key])
            measured+=sum(8*len(z['rows'])*(int(z['end'])-int(z['begin'])) for z in ledgers)
            field=p.fixed_field(view,endpoint)
            collected.append((str(c),p.metrics.physical(view,field),state['components'][1],target['components'][1]))
        require(run['counters']==dict(directions=measured,light_direction_slots=2*measured)
                and all(v<=p.HELD_WORK[k] for k,v in run['counters'].items()),'Detached held work')
        physical={key:np.concatenate([x[1][key] for x in collected]) for key in collected[0][1]}
        def routes(pred,target):
            return {role:component_errors(pred[:,i],target[:,i]) for i,role in enumerate(p.ROLES)}
        traj=f'{arm}/trajectory.json'
        output[arm]=dict(endpoint=endpoint,physical=p.metrics.physical_summary(physical,physical['eligible']),
                         per_camera={c:routes(pred,target) for c,_,pred,target in collected},
                         rendering=routes(np.concatenate([x[2] for x in collected]),np.concatenate([x[3] for x in collected])),
                         trajectory=g.read(g.check(root/'train'/traj,train_receipt['outputs'][traj])),
                         convergence=dict(max_abs=max(gate['maximum_rgb_difference'] for gate in convergence),
                                          max_relative_l2=max(gate['relative_l2'] for gate in convergence)),
                         held_work=run['counters'],training_work=train_receipt['arms'][arm])
    points=output[p.uniform.ARMS[0]]['physical']['relative_Q']['n']
    require(points==f['held_points'],'Wrong held support count')
    g.write(root/'summary.json',dict(p.identity(args),arms=output,points=points,
            training_verification=g.item(root/'training-verification.json'),held_receipt=g.item(folder/'receipt.json'),
            training_seconds=train_receipt['seconds'],held_seconds=r['seconds'],
            peak_training_GPU_bytes=train_receipt['peak_GPU_bytes'],peak_held_GPU_bytes=r['peak_GPU_bytes']))
    plot(root,output)
    g.write(root/'verification.json',dict(p.identity(args),summary=g.item(root/'summary.json'),
                                         figure=g.item(root/'uniform-width.png')))


def plot(root,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(1,3,figsize=(10,3.1),layout='constrained')
    for arm,result in output.items():
        trajectory=result['trajectory']
        for i,ax in enumerate(axes[:2]):
            ax.plot([x['step'] for x in trajectory],[x['widths'][i] for x in trajectory],'-o',label=arm)
        axes[2].plot((0,1),[result['rendering'][role]['RGB']['RMSE'] for role in p.ROLES],'-o',label=arm)
    for ax,title in zip(axes[:2],('Major width','Minor width')):
        ax.set(xlabel='Optimizer updates',ylabel=title)
    axes[0].legend(frameon=False)
    axes[2].set(xticks=(0,1),xticklabels=('Original','Rotated'),ylabel='Held RGB RMSE')
    fig.savefig(root/'uniform-width.png',dpi=210)
    plt.close(fig)
