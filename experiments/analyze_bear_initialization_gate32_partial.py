"""Summarize sealed V2 prefixes after the mandatory gradient gate stopped execution."""
import argparse
from pathlib import Path
from shutil import copyfile
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from benchmarks.bell_nero_gate29 import check, item, read, write
from experiments.analyze_bear_initialization_gate32 import coarse_surface, summary
from experiments.bear_initialization_gate32_train import PROBES, SNAPSHOTS
from infrastructure.signatures import require

HERE=Path(__file__).resolve().parents[1]
SUCCESS=('m03-s3','m03-s1')
FAILED='m01-s3'


def aggregate(probe, first, second):
    x,y=[probe['terms'][name]['weighted_gradient_norm'] for name in (first,second)]
    cos=probe['cosines'][first+'__'+second]
    # Frozen cosines are undefined when a component is zero or below the norm floor.
    magnitude=np.sqrt(max(0.,x*x+y*y+2*x*y*(0. if cos is None else cos)))
    return float(magnitude)


def collect(batch, out):
    plan=read(batch/'freeze.json')
    approval=read(batch/'authorization.json')
    require(plan['protocol']==approval['protocol']=='bear-initialization-gate32-v2'
            and approval['freeze_sha256']==item(batch/'freeze.json')['sha256']
            and approval['output']==plan['output']==str(batch)
            and (batch/'host-exit-code.txt').read_text().strip()=='1'
            and not (batch/'verification.json').exists()
            and not any((batch/arm).exists() for arm in plan['arms'][3:]),
            'Detached or unexpectedly complete Gate 32 execution')
    runs={}
    grids={}
    for arm in plan['arms'][:3]:
        root=batch/arm
        r=read(root/'receipt.json')
        success=arm in SUCCESS
        require(r['study_arm']==arm and all(r[k]==approval[k] for k in ('commit','freeze_sha256','protocol'))
                and r['authorization_sha256']==item(batch/'authorization.json')['sha256']
                and (batch/f'{arm}-container-absent.txt').read_text().strip()=='absent'
                and (batch/f'{arm}-exit-code.txt').read_text().strip()==('0' if success else '1')
                and r['adam_returns']==(1000 if success else 749)
                and r['checkpoint_loads']==int(success)
                and r['status']==('complete' if success else 'failed')
                and r['cleanup_verified']==success, 'Detached Gate 32 partial phase evidence')
        if success:
            check(root/'checkpoints/model.pth',r['endpoint_checkpoint'])
            require(r['step_1000_gate']['passed'] and r['work']==plan['native_work_per_arm'],
                    'Detached completed Gate 32 cell')
        else:
            require(r['error']==dict(type='SignatureError',message='Diagnostic vs actual SDF backward mismatch')
                    and not list(root.rglob('*.pth')), 'Unexpected Gate 32 stop boundary')
        require(tuple(p['step'] for p in r['probes'])==PROBES[:len(PROBES) if success else 6],
                'Unexpected saved probe chronology')
        scored={}
        grids[arm]={}
        for step in SNAPSHOTS if success else SNAPSHOTS[:4]:
            name=f'snapshot-{step:04d}.npz'
            with np.load(check(root/name,r['snapshots'][str(step)]['identity']),allow_pickle=False) as z:
                _,s=coarse_surface(z['raw_SDF'],z['voxel_vertices'],z['voxel_faces'])
                use=z['target_mask'].reshape(-1).astype(bool)
                require(len(use)==128 and use.sum()==64,'Detached fitted opacity panel')
                s['opacity']={k:{'masked_foreground':summary(z[k].reshape(-1)[use]),
                                 'masked_background':summary(z[k].reshape(-1)[~use])} for k in ('acc','fg_acc')}
                grids[arm][step]=z['raw_SDF']
            scored[str(step)]=s
        aggregates=[dict(step=p['step'],mask_gradient_l2=aggregate(p,'foreground','background'),
                         stability_gradient_l2=aggregate(p,'inner','outer'),cosine=p['cosines']['mask__stability'])
                    for p in r['probes']]
        result=dict(status=r['status'],optimizer_returns=r['adam_returns'],checkpoint_reads=r['checkpoint_loads'],
                    training_prefix_sha256=r['training_prefix_sha256'],panel_sha256=r['fixed_ray_panel_sha256'],
                    initial_state_sha256=r['initial_state_sha256'],native_work=r['work'],study_work=r['study_work'],
                    snapshots=scored,aggregate_gradients=aggregates,wall_seconds=r['wall_seconds'],
                    probe_seconds=sum(p['diagnostic_wall_seconds'] for p in r['probes']),
                    snapshot_seconds=sum(s['wall_seconds'] for s in r['snapshots'].values()),
                    last_probe_index=r['probes'][-1]['step'],validation=r.get('last_validation'),
                    end_network_sha256=r.get('endpoint_network_sha256'))
        if success:
            result.update(peak_cuda_allocated_bytes=r['peak_cuda_allocated_bytes'],peak_RSS_bytes=r['peak_RSS_bytes'])
        runs[arm]=result
    for key in ('training_prefix_sha256','panel_sha256','initial_state_sha256'):
        require(len({r[key] for r in runs.values()})==1,'Paired input mismatch '+key)
    base=read(batch/SUCCESS[0]/'receipt.json')
    prior=read(HERE/'docs/results/publication_gate32/failed-v1/reference-1k-witness.json')
    compare=dict(initial_state_same=base['initial_state_sha256']==prior['reference_initial_sha256'],
                 saved_training_witnesses_equal=base['training_witnesses']==prior['native_probe_rows'],
                 native_validation_equal=base['step_1000_gate']['validation']==prior['validation'])
    require(all(x[0].tobytes()==grids[SUCCESS[0]][0].tobytes() for x in grids.values()),'Initial SDF differs')
    pair={}
    left,right=[grids[arm] for arm in SUCCESS]
    for step in left:
        pair[str(step)]=dict(raw_SDF_bit_identical=left[step].tobytes()==right[step].tobytes(),
            max_absolute_raw_SDF=float(np.max(abs(left[step]-right[step]))),
            negative_sign_disagreement=int(np.count_nonzero((left[step]<0)!=(right[step]<0))))
    archive={p.relative_to(batch).as_posix():item(p) for p in sorted(batch.rglob('*'))
             if p.is_file() and not p.is_symlink() and 'runtime-source' not in p.relative_to(batch).parts}
    require(not out.exists(),'Partial report directory must be fresh')
    out.mkdir()
    for leaf in ('authorization.json','host-exit-code.txt','image-id.txt','tmux-server.pid'):
        copyfile(batch/leaf,out/leaf)
    for arm in plan['arms'][:3]:
        for name in ('exit-code','container-absent'):
            leaf=f'{arm}-{name}.txt'
            copyfile(batch/leaf,out/leaf)
        copyfile(batch/arm/'receipt.json',out/f'{arm}-receipt.json')
    tail=(batch/f'{FAILED}-console.txt').read_text().splitlines()[-30:]
    (out/'failure-traceback.txt').write_text('\n'.join(tail)+'\n')
    plot(out,runs,grids)
    write(out/'saved-prefix-analysis.json',dict(arms=runs,completed_reference_pair=pair,reference_1k=compare,
        failed_probe_zero_based_iteration=749,failed_probe_values_persisted=False,
        unstarted=plan['arms'][3:],scope='Saved arrays and receipts, no scan queries or new extraction'))
    write(out/'execution-manifest.json',dict(commit=approval['commit'],freeze_sha256=approval['freeze_sha256'],
        authorization_sha256=item(batch/'authorization.json')['sha256'],protocol=approval['protocol'],
        output=str(batch),host_exit=1,full_offline_verifier_started=False,arm_completion={k:r['status'] for k,r in runs.items()},
        artifacts=archive,source_staging_bound_by='approved freeze native_sources',
        analysis=item(out/'saved-prefix-analysis.json'),figure=item(out/'saved-prefix-trajectories.pdf')))


def plot(out,runs,grids):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors=('#006D77','#B34227','#60589C')
    labels=('Mask .3, stability 3','Mask .3, stability 1','Mask .1, stability 3 (partial)')
    fig,axes=plt.subplots(2,3,figsize=(11,6.1),layout='constrained')
    for (arm,r),color,label in zip(runs.items(),colors,labels):
        rows=r['aggregate_gradients']
        axes[0,0].plot([p['step'] for p in rows],[p['mask_gradient_l2'] for p in rows],'.-',color=color,label=label)
        axes[0,1].plot([p['step'] for p in rows],[p['stability_gradient_l2'] for p in rows],'.-',color=color)
        z=r['snapshots']
        steps=[int(k) for k in z]
        for cohort,ls in zip(('masked_foreground','masked_background'),('-','--')):
            axes[0,2].plot(steps,[s['opacity']['fg_acc'][cohort]['mean'] for s in z.values()],
                           linestyle=ls,marker='.',color=color)
        axes[1,0].plot(steps,[s['negative_cell_volume'] for s in z.values()],'.-',color=color)
    axes[0,0].legend(fontsize=7,frameon=False)
    for ax,title,x in zip(axes.flat[:4],
        ('Weighted mask gradient norm','Weighted stability gradient norm',
         'Foreground opacity by binary mask class','Supported negative SDF volume'),
        ('Pre-update iteration','Pre-update iteration','Completed updates','Completed updates')):
        ax.set_title(title,fontsize=10)
        ax.set_xlabel(x)
        ax.set_xlim(-30,1030)
        ax.grid(alpha=.18)
    axes[0,1].set_ylim(-.07,.12)
    axes[0,1].set_yticks([0])
    axes[0,2].set_ylabel('FG solid, BG dashed')
    axes[1,0].set_ylabel('Normalized volume')
    axis=np.linspace(-1,1,64)
    for ax,step in zip(axes[1,1:],(500,1000)):
        for arm,color in zip(runs,colors):
            field=grids[arm].get(step)
            if field is not None:
                ax.contour(axis,axis,field[:,32,:].T,levels=[0],colors=[color],linewidths=[1.2])
        ax.set_title(f'Central raw-SDF section, {step} updates',fontsize=10)
        ax.set_aspect('equal')
        ax.set(xlabel='World X',ylabel='World Z')
    fig.savefig(out/'saved-prefix-trajectories.pdf',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('batch',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    collect(args.batch,args.output)
