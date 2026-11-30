"""File-only preservation and diagnostics of the interrupted Gate 13 v2 batch.

Never admits an incomplete endpoint or starts/resumes native work. No pickle load.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from benchmarks import bell_material_geometry_gate13_v2 as m
from benchmarks.bell_dense_known_l2_v1 import index_batches
from benchmarks.bell_known_l2_v1 import validate_map
from benchmarks.donut_recovery_v1 import numeric
from benchmarks.neural_observation_e16 import compatibility
from experiments.analyze_bell_material_geometry_gate13 import physical,summarize,distribution,known_support
from infrastructure.bell_material_initial_gate13_v2 import valid_record

SHA='3a91ed2ef74e013dc579789a54d95a44f45623d0912868ee353f484d9627e64e'
COMMIT='1189a8b9077830f93d331e076250bd985ca67cfa'
AUTH_SHA='6693178ca48fecc31f6be7e4eda58151f6e0e0c2893dc4b6133f8837f8973b3c'
SAVED=(0,2000,4000,6000)


def inspect_endpoint(root,step,camera,view):
    """Diagnose strict replay failures without admitting or relaxing them."""
    base=root/f'step-{step:05d}';a=numeric(base/f'camera-{camera}/materials.npz')
    saved=numeric(base/f'camera-{camera}-errors.npz');mask=a['hit_mask']
    np.testing.assert_array_equal(np.flatnonzero(mask),view['pixel_indices'])
    np.testing.assert_array_equal(saved['geometry_hit_mask'],view['hit_mask'])
    for name,key in [('position','position'),('normal','normals')]:
        np.testing.assert_array_equal(a[name][mask],view[key].astype(np.float32))
    truth=view['linear_components'][:,2]
    np.testing.assert_array_equal(a['linear_gt'][mask],truth.astype(np.float32))
    mx,my=a['mx'][mask],a['my'][mask];t,b=2*a['tangents'][mask]-1,2*a['bitangents'][mask]-1
    q=mx[:,:,None]**2*t[:,:,None]*t[:,None,:]+my[:,:,None]**2*b[:,:,None]*b[:,None,:]
    np.testing.assert_array_equal(a['Q_world'][mask],q)
    recomputed,_=m.point_errors(dict(mx=mx,my=my,kd=a['kd'][mask],metallic=a['metallic'][mask],Q_world=q,
                                    axis=np.where(mx>=my,t,b)),{k:view[k] for k in m.TARGET_KEYS})
    replay={}
    for key,value in recomputed.items():
        actual=saved[key];m.require(actual.shape==value.shape,'Physical error array shape changed')
        if value.dtype==bool:
            count=int((actual!=value).sum());maximum=float(count>0)
        else:
            diff=abs(actual.astype(float)-value);count=int((diff>2e-12).sum());maximum=float(diff.max())
        replay[key]=dict(passed=count==0,violations=count,maximum_absolute_difference=maximum)
        if key=='orientation_degrees':
            eligible=saved['orientation_eligible'];diff=abs(actual-value)
            replay[key]['eligible_maximum_absolute_difference']=float(diff[eligible].max()) if eligible.any() else None
    return a,saved,a['linear_rgb'][mask].astype(float),truth,replay


def verify_streams(root,f,updates):
    path=root/'photometric-indices.u32le'
    m.require(path.stat().st_size==updates*512*4,'Unexpected partial index prefix length')
    with path.open('rb') as stream:
        for expected in index_batches(f['support']['fitting_observations'],6033,updates,512):
            actual=np.frombuffer(stream.read(512*4),dtype='<u4')
            np.testing.assert_array_equal(actual,expected)
        m.require(not stream.read(1),'Trailing partial index data')
    previous=None;probes=[];count=0
    with (root/'sampling-tapes.jsonl').open() as stream:
        for count,line in enumerate(stream,1):
            row=json.loads(line);m.require(row['step']==count-1,'Sampling ledger is not an exact prefix')
            requests=row['requests']
            expected=[('rand',[512,1024]),('rand',[512,1024]),('rand',[512,1,1]),('rand',[512,1]),('normal',[512,1])]
            m.require([(r['function'],r['shape']) for r in requests]==expected and
                all(r['dtype']=='torch.float32' and r['device']=='cuda:0' for r in requests),'Sampler request policy differs')
            chain=[row['RNG_before'],*[r['RNG_after'] for r in requests]]
            m.require(all(r['RNG_before']==chain[i] for i,r in enumerate(requests)) and
                row['RNG_after']==chain[-1] and (previous is None or previous==row['RNG_before']),
                'CUDA RNG continuity differs, including evaluation boundaries')
            previous=row['RNG_after']
            if row['step'] in (0,1999,3999,5999):
                m.require(all(len(r['values_sha256'])==64 for r in requests),'Missing actual-draw probe hashes')
                probes.append(row['step']+1)
    m.require(count==updates and probes==[1,2000,4000,6000],'Incomplete sampling prefix')
    return dict(index_prefix_sha256=m.digest(path),rows=count,actual_value_probe_updates=probes,
                within_Oracle_RNG_continuity_verified=True,paired_O1_parity_verified=False)


def loss_summary(history):
    return {label:{k:distribution([row[k] for row in rows]) for k in
        ('RGB_loss','material_prior','diffuse_white_prior','preclip_gradient_l2')}
        for label,rows in [('first_500',history[:500]),('last_500',history[-500:])]}


def analyze(output):
    f=m.freeze(m.ROOT/m.FREEZE,SHA);batch=Path(f['host_output']);root=batch/'K1-Oracle'
    m.require(output.resolve()==output and not output.exists() and output.parent==batch.parent and
              output!=batch and batch not in output.parents,'Fresh sibling file-only analysis directory required')
    a=m.read(batch/'authorization.json');r=m.read(root/'recovery.json')
    m.require(a==m.authorization(f,COMMIT,SHA) and m.digest(batch/'freeze.json')==SHA and
        m.digest(batch/'authorization.json')==AUTH_SHA and
        (batch/'image-id.txt').read_text().strip()==m.IMAGE,'Foreign authorization/runtime identity')
    m.require((batch/'K1-Oracle-exit-code.txt').read_text().strip()=='124' and
        (batch/'K1-Oracle-container-absent.txt').read_text().strip()=='absent' and
        not (batch/'K1-O1').exists() and not (root/'checkpoint-10000.pth').exists() and
        r['status']=='failed' and not r['scientific_work_complete'] and not r['cleanup_verified'] and
        r['optimizer_returns']==6210 and r['commit']==COMMIT and r['freeze_sha256']==SHA and
        r['authorization_sha256']==AUTH_SHA and r['protocol']==m.PROTOCOL and
        r['error']=='InterruptedError: Geometry execution interrupted by signal 15', 'Unexpected failure disposition')
    m.require(r['effective_shader']==f['shader'] and r['policy']==f['policy'] and r['backend']==f['backend'] and
              [e['step'] for e in r['saved_endpoints']]==list(SAVED),'Foreign partial scientific settings')
    # Deliberately retain the original full-completion rejection.
    try:m.completed(batch,'K1-Oracle',f,COMMIT,SHA,AUTH_SHA)
    except ValueError:completion_rejected=True
    else:raise ValueError('Incomplete batch must never pass the frozen completion gate')
    valid_record(r['initial'],m.read(Path(f['base_initial']['path'])))
    m.require(r['initial']==m.read(root/'initial.json'),'Initial records differ')
    witness=m.read(root/'initialization-witness.json')
    m.require(witness['passed'] and witness['live_state_unchanged'] and
        witness['actual_state_sha256']==r['initial']['state_sha256'] and
        witness['projected_state_sha256']==r['initial']['anchor_projection_sha256'],'Initialization proof failed')
    _,data=m.dataset(f,m.paths(),'oracle')
    m.require(m.support_identity(data)==f['support'],'Observation inventory changed')
    history=[json.loads(line) for line in (root/'training.jsonl').read_text().splitlines()]
    m.require([x['completed_updates'] for x in history]==list(range(1,6211)) and
        history[0]['parameter_displacement_L1']==0<history[1]['parameter_displacement_L1'] and
        all(np.isfinite([x[k] for k in ('lr','RGB_loss','material_prior','diffuse_white_prior','preclip_gradient_l2')]).all()
            and np.isfinite(list(x['gradient_groups'].values())).all() and
            x['gradient_groups']['outer_light']==x['gradient_groups']['inner_light']==0 for x in history),
        'Optimization prefix or finite/material-only gradient checks failed')
    for step,row in enumerate(history):
        progress=(min(step,100000)-1000)/(100000-1000)
        factor=step/1000 if step<1000 else (np.cos(progress*np.pi)+1.0)*.5*(1-.2)+.2
        m.require(row['lr']==.0005*factor,'Original LR schedule differs')
    probes=[x for x in history if 'gradient_interactions' in x]
    m.require([x['completed_updates'] for x in probes]==[1,2000,4000,6000] and
        all(x['gradient_interactions']['terms']['diffuse_white']['gradient_l2']==0 for x in probes),
        'Known-light gradient diagnostic prefix differs')
    streams=verify_streams(root,f,len(history))
    chunks=sum((v['common']+511)//512 for v in f['support']['cameras']);n=f['support']['evaluation_observations']
    expected=dict(shader_calls=6210+32+len(SAVED)*8*chunks,
        shadow_rays=(6210*512+32*24+len(SAVED)*8*n)*1536,component_reverse_sweeps=5*len(probes))
    m.require(expected==r['counters'],'Partial work counters disagree with the completed states')
    cp=sorted(p.name for p in root.glob('checkpoint-*.pth'))
    m.require(cp==[f'checkpoint-{s:05d}.pth' for s in SAVED[1:]],'Unexpected saved checkpoint inventory')
    gate=numeric(root/'native-reference-gate.npz');d=data[58];ix=np.linspace(0,len(d['pixel_indices'])-1,24).astype(int)
    np.testing.assert_array_equal(gate['pixel_indices'],d['pixel_indices'][ix])
    for key,size in [('coarse',256),('reference',512)]:
        z=numeric(m.paths()['gate12']/f'58-oracle-base-{size}.npz');j=np.searchsorted(z['pixels'],d['pixel_indices'][ix])
        np.testing.assert_array_equal(z['pixels'][j],d['pixel_indices'][ix])
        np.testing.assert_array_equal(gate[key],z['components'][j,0,2])
    replay=compatibility(gate['native_draws'],gate['reference'],abs(gate['reference']-gate['coarse']),
                          m.POLICY['compatibility_absolute'],m.POLICY['compatibility_relative'])
    m.require(replay['passed'] and r['native_reference_gate']['passed'],'Compatibility replay failed')
    output.mkdir();metrics={};per_camera=[];temporal={};figures={};previous_light=None;replay_totals={}
    for step in SAVED:
        print('Verifying saved Oracle state',step,flush=True)
        groups={k:[] for k in ('fitting','validation','held_out')}
        for camera,d in data.items():
            arrays,errors,rgb,truth,replay=inspect_endpoint(root,step,camera,d)
            for key,check in replay.items():
                total=replay_totals.setdefault(key,dict(passed=True,violations=0,maximum_absolute_difference=0.))
                total['passed'] &= check['passed'];total['violations']+=check['violations']
                total['maximum_absolute_difference']=max(total['maximum_absolute_difference'],check['maximum_absolute_difference'])
            values,_=physical(arrays,d)
            np.testing.assert_allclose(values['Q_receiving'],errors['Q_relative'],atol=2e-12,rtol=0)
            # Report SAVED native angles and eligibility, retaining the above
            # failed strict replay as a blocker. Do not relabel it a pass.
            values['orientation_receiving']=errors['orientation_degrees']
            values['orientation_eligible']=errors['orientation_eligible']
            z=numeric(root/f'native-draws/step-{step:05d}-camera-{camera}.npz')
            np.testing.assert_array_equal(z['component_reference_indices'],[2,0,1])
            for j,key in enumerate(('linear_rgb','linear_diffuse','linear_specular')):
                np.testing.assert_array_equal(z['draws'].mean(0)[:,j],arrays[key][arrays['hit_mask']])
            se=np.std(z['draws'].astype(float),axis=0,ddof=1)/np.sqrt(8)
            stored=numeric(root/f'step-{step:05d}/camera-{camera}-errors.npz')['native_component_SE'].reshape(-1,3,3)[d['pixel_indices']]
            np.testing.assert_allclose(stored,se,atol=2e-7,rtol=0)
            values.update(RGB_squared=((rgb-truth)**2).mean(1),RGB_reference_squared=(truth**2).mean(1),
                diffuse_squared=((arrays['linear_diffuse'][arrays['hit_mask']]-d['linear_components'][:,0])**2).mean(1),
                specular_squared=((arrays['linear_specular'][arrays['hit_mask']]-d['linear_components'][:,1])**2).mean(1),
                native_RGB_SE_squared=(se[:,0]**2).mean(1))
            split='fitting' if str(camera) in m.split()['train'] else 'validation' if camera==58 else 'held_out'
            groups[split].append(values)
            cosine=(d['normals']*d['outgoing']).sum(1)
            row=dict(step=step,camera=camera,split=split,strict_frozen_error_replay=replay,
                physical=summarize(values,np.ones(len(rgb),bool)),
                grazing=summarize(values,cosine<.1),weak_truth=summarize(values,m.old.gap(d['widths_major_minor'])<.1),
                support=known_support(d,arrays),linear_RGB_RMSE=float(np.sqrt(values['RGB_squared'].mean())),
                linear_RGB_relative_L2=float(np.sqrt(values['RGB_squared'].sum()/values['RGB_reference_squared'].sum())))
            per_camera.append(row)
            temporal.setdefault(camera,{})[step]=(values['orientation_receiving'],values['orientation_eligible'])
            if str(camera) in m.split()['held_view_nvs']:
                figures.setdefault(camera,{})[step]=(arrays,values)
        metrics[str(step)]={}
        for name,parts in groups.items():
            v={k:np.concatenate([part[k] for part in parts]) for k in parts[0]}
            summary=summarize(v,np.ones(len(v['Q_receiving']),bool))
            summary.update(linear_RGB_RMSE=float(np.sqrt(v['RGB_squared'].mean())),
                linear_RGB_relative_L2=float(np.sqrt(v['RGB_squared'].sum()/v['RGB_reference_squared'].sum())),
                linear_diffuse_RMSE=float(np.sqrt(v['diffuse_squared'].mean())),linear_specular_RMSE=float(np.sqrt(v['specular_squared'].mean())),
                native_eight_draw_RGB_SE_RMS=float(np.sqrt(v['native_RGB_SE_squared'].mean())))
            metrics[str(step)][name]=summary
        light=numeric(root/f'step-{step:05d}/illumination.npz');validate_map(light['linear_RGB'],light['known_linear_RGB'])
        if previous_light is not None:np.testing.assert_array_equal(previous_light,light['linear_RGB'])
        previous_light=light['linear_RGB']
    temporal_angles={}
    for split in ('fitting','validation','held_out'):
        cams=[c for c in data if ('fitting' if str(c) in m.split()['train'] else 'validation' if c==58 else 'held_out')==split]
        masks={c:np.logical_and.reduce([temporal[c][s][1] for s in SAVED]) for c in cams}
        temporal_angles[split]={str(s):distribution(np.concatenate([temporal[c][s][0][masks[c]] for c in cams])) for s in SAVED}
    plots(output,metrics,history,figures,data)
    # Measure the exact current native guard expression, read-only and on host.
    scans=[]
    for _ in range(3):
        t=time.monotonic();size=sum(p.stat().st_size for p in root.rglob('*') if p.is_file());scans.append(time.monotonic()-t)
    successful_scans=2*r['counters']['shader_calls']+len(history)+len(probes)
    summary=dict(status='VERIFIED_PARTIAL_TIMEOUT',decision='BLOCKED',primary_endpoint=10000,primary_endpoint_complete=False,
        completed_Oracle_updates=6210,O1_started=False,compensation_comparison_available=False,
        initialization_projection_verified=True,native_compatibility=replay,streams=streams,counters=expected,
        saved_states=list(SAVED),metrics=metrics,temporal_common_orientation=temporal_angles,
        loss_windows=loss_summary(history),gradient_probes=probes,coverage=m.read(m.ROOT/m.INVENTORY)['coverage'],
        strict_frozen_error_metric_replay=replay_totals,
        full_offline_acceptance_passed=False,
        frozen_completion_gate_rejects_partial=completion_rejected,
        native_cleanup_flag=r['cleanup_verified'],owned_container_absent_receipt=True,
        peak_resource_metrics_available='resources' in r,owned_bytes=size,
        source_inferred_successful_budget_scans=successful_scans,host_final_tree_scan_seconds=scans,
        scan_caveat='Host final-tree measurements are not native timing attribution; the tree grew during execution.',
        elapsed_native_seconds=r['elapsed_seconds'],exit_code=124,inner_watchdog_seconds=f['resources']['inner_seconds'],
        checkpoint_roundtrips_source_inferred=3,new_checkpoint_deserializations=0,new_scientific_execution=False,
        interpretation='No 10k or paired geometry outcome. All states are partial diagnostics; native SE does not bound deterministic estimator bias.')
    m.write(output/'summary.json',summary);m.write(output/'per-camera.json',per_camera)
    print('Hashing original native artifacts without deserializing checkpoints',flush=True)
    native={p.relative_to(batch).as_posix():m.item(p) for p in sorted(batch.rglob('*')) if p.is_file()}
    m.write(output/'artifact-manifest.json',dict(native_root=str(batch),native_commit=COMMIT,freeze_sha256=SHA,
        authorization_sha256=AUTH_SHA,analyzer=m.item(Path(__file__).resolve()),native_files=native,
        files={p.relative_to(output).as_posix():m.item(p) for p in output.rglob('*') if p.is_file()}))
    print(output/'summary.json',flush=True)


def plots(out,metrics,history,figures,data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from benchmarks.bell_e11 import linear_to_srgb
    fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
    x=[v['completed_updates'] for v in history]
    for ax,key in zip(axes[0],('RGB_loss','material_prior','preclip_gradient_l2')):
        ax.plot(x[::20],[v[key] for v in history[::20]],lw=.8);ax.set_title(key);ax.set_yscale('log')
    for ax,key,stat in zip(axes[1],('Q_receiving','major_bias','minor_bias'),('median','mean','mean')):
        for split,style in [('fitting','-'),('validation',':'),('held_out','--')]:
            ax.plot(SAVED,[metrics[str(s)][split][key][stat] for s in SAVED],style+'o',label=split)
        ax.set_title(key+' '+stat);ax.legend(fontsize=7)
    for ax in axes.flat:ax.set_xlabel('Oracle completed updates (partial)');ax.grid(alpha=.2)
    fig.suptitle('Gate 13 v2 timeout: 10k endpoint and K1-O1 absent')
    fig.savefig(out/'partial-trajectories.png',dpi=220);fig.savefig(out/'partial-trajectories.pdf');plt.close(fig)
    for camera,states in figures.items():
        fig,axes=plt.subplots(4,5,figsize=(11,8),constrained_layout=True)
        target=data[camera]['full_linear_components'][:,2].reshape(128,128,3)
        for row,s in enumerate(SAVED):
            a,v=states[s];mask=a['hit_mask'];pred=a['linear_rgb'].copy()
            pred[data[camera]['hit_mask']&~mask]=[1,0,1]
            axes[row,0].imshow(linear_to_srgb(np.clip(target,0,1)));axes[row,1].imshow(linear_to_srgb(np.clip(pred,0,1)))
            for col,key,cap,signed in [(2,'RGB_squared',.05,False),(3,'Q_receiving',1.,False),(4,'minor_bias',.15,True)]:
                im=np.full((128,128),np.nan);im[mask]=np.sqrt(v[key]) if key=='RGB_squared' else v[key]
                artist=axes[row,col].imshow(im,vmin=-cap if signed else 0,vmax=cap,cmap='coolwarm' if signed else 'magma')
                if row==3:fig.colorbar(artist,ax=axes[:,col],shrink=.6)
            axes[row,0].set_ylabel(str(s)+' updates',fontsize=9)
            for col in range(5):
                axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
                if row==0:axes[row,col].set_title(('Original target','Oracle prediction','Linear RGB RMSE','Relative Q error','Minor signed bias')[col],fontsize=9)
        fig.suptitle(f'Camera {camera}: Oracle partial progression; 10k/O1 unavailable\nDisplay-only fixed scales; magenta = unscored foreground')
        fig.savefig(out/f'camera-{camera}-partial.png',dpi=220);fig.savefig(out/f'camera-{camera}-partial.pdf');plt.close(fig)


if __name__=='__main__':
    c=argparse.ArgumentParser(description=__doc__);c.add_argument('--output',required=True,type=Path);a=c.parse_args()
    analyze(a.output)
