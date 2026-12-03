from pathlib import Path
from shutil import copyfile
import csv,json
import numpy as np
from benchmarks import bell_practical_joint_gate23 as m
from experiments import analyze_bell_practical_joint_gate23 as a
from experiments.bell_tensor_gate16_v2 import reference_map
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

f=m.read(m.ROOT/m.FREEZE);p=m.paths(f);batch=Path(f['host_output'])
analysis=batch/'analysis';pub=batch/'publication'
out=m.ROOT/'docs/results/publication_gate23/complete-v2';out.mkdir()
copyfile(__file__,out/'figure_source.py')
for source in (pub,analysis):
    for path in source.iterdir():
        if path.suffix in ('.pdf','.csv','.json') and path.name not in ('manifest.json','summary.json','training-trajectory.csv','artifact-manifest.json'):
            copyfile(path,out/path.name)
copyfile(batch/'held-offline-admission.json',out/'held-offline-admission.json')
copyfile(batch/'post-interruption-docker-events.jsonl',out/'held-docker-events.jsonl')
copyfile(batch/'host-observed-fitting-mounts.json',out/'fitting-mounts.json')
copyfile(batch/'post-interruption-analysis-completion.json',out/'file-only-analysis-completion.json')
copyfile(batch/'publication-schema-stop/reason.json',out/'publication-schema-stop.json')
native=m.read(batch/m.ARM/'recovery.json')
diag=dict(native_RGB={},uncertainty={},full_support_contributions={})
for split,cameras in [('fitting',f['splits']['train']),('validation',f['splits']['validation']),('held',f['splits']['held_view_nvs'])]:
    metrics=native['saved_endpoints'][-1]['metrics']
    diag['native_RGB'][split]=dict(positive_geometry_RMSE=float(np.sqrt(sum(metrics[c]['RGB_linear_RMSE']**2*f['counts'][c] for c in cameras)/sum(f['counts'][c] for c in cameras))),
        full_raster_RMSE=float(np.sqrt(np.mean([metrics[c]['full_raster_RGB_RMSE']**2 for c in cameras]))),
        positive_geometry_pixels=sum(f['counts'][c] for c in cameras),full_raster_pixels=len(cameras)*128**2)
groups={};standard_error={};native_difference={}
for c in f['splits']['held_view_nvs']:
    view=m.view(f,p,int(c));ids=view['pixel_indices'];raw=m.numeric(batch/'held'/f'camera-{c}.npz')
    valid=m.numeric(batch/'held'/f'camera-{c}-support.npz')['true_defined']
    for light,role in [('estimated',0),('L1',1),('third',2)]:
        truth=a.full_truth(f,p,batch,c,'third' if light=='third' else 'L1')
        full=np.zeros((128**2,3,3));full[truth['pixels']]=truth['components'][1,:,0]
        prediction=np.zeros_like(full);prediction[ids]=raw['components'][1,:,role]
        oracle=np.isin(np.arange(128**2),truth['pixels']);recon=np.isin(np.arange(128**2),ids)
        qualified=np.zeros(128**2,bool);qualified[ids[valid]]=True
        cohorts=dict(valid_physical=qualified,invalid_common=oracle&recon&~qualified,
            excess=recon&~oracle,missing=oracle&~recon,shared_background=~oracle&~recon)
        for name,mask in cohorts.items():
            for k,component in enumerate(('diffuse','specular','RGB')):
                groups.setdefault((light,name,component),[]).append(a.residual_sums(prediction[mask,k],full[mask,k]))
    draws=m.numeric(batch/m.ARM/f'native-draws/step-10000-camera-{c}.npz')['draws'][:,:,[1,2,0]]
    mean=draws.mean(0);se=draws.std(0,ddof=1)/np.sqrt(8)
    for k,name in enumerate(('diffuse','specular','RGB')):
        standard_error.setdefault(name,[]).append(a.residual_sums(se[:,k],np.zeros_like(se[:,k])))
        native_difference.setdefault(name,[]).append(a.residual_sums(mean[:,k],raw['components'][1,:,0,k]))
diag['full_support_contributions']=[dict(light=light,cohort=cohort,component=component,**a.pool_scores(parts))
    for (light,cohort,component),parts in groups.items()]
for name in standard_error:
    diag['uncertainty'][name]=dict(native_mean_SE_RMS=a.pool_scores(standard_error[name])['RMSE'],
        native_independent_RMS=a.pool_scores(native_difference[name])['RMSE'])
with (analysis/'independent-RGB.csv').open() as stream:rows=list(csv.DictReader(stream))
grid={}
for role in m.ROLES:
    selected=[r for r in rows if r['role']==role and r['scope']=='common_physical']
    for component in ('diffuse','specular','RGB'):
        count=sum(int(r['count'])*3 for r in selected)
        grid[role+'/'+component]={key:float(np.sqrt(sum(float(r[component+'_'+key])**2*int(r['count'])*3 for r in selected)/count))
            for key in ('prediction_grid_RMSE','target_grid_RMSE','grid_delta_RMSE')}
diag['pooled_common_grid_changes']=grid
m.write(out/'additional-diagnostics.json',diag)

plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
comparison=m.read(pub/'matched-comparison.json');methods=['Gate19','Gate20','Gate23']
labels=['Gate 19\nKnown L1\nBroad O1','Gate 20\nJoint\nOracle','Gate 23\nJoint\nSame-acquisition G']
colors=['#777777','#d18a2a','#1874a5']
fig,axes=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
x=np.arange(3)
for j,key in enumerate(('median','p95','p99')):
    axes[0].bar(x+(j-1)*.23,[comparison['physical'][name]['Q_source'][key] for name in methods],.23,label=key)
axes[0].set_ylabel('Source Q relative error');axes[0].set_ylim(0,.31);axes[0].legend(ncol=3,fontsize=8)
for j,key in enumerate(('source_major_error','source_minor_error')):
    axes[1].bar(x+(j-.5)*.3,[comparison['physical'][name][key]['mean'] for name in methods],.3,label=key.split('_')[1])
axes[1].set_ylabel('Sorted width MAE');axes[1].set_ylim(0,.026);axes[1].legend(ncol=2,fontsize=8)
axes[2].bar(x,[comparison['physical'][name]['common_orientation']['p95'] for name in methods],color=colors)
axes[2].set_ylabel('Common-eligible orientation\np95 (degrees)');axes[2].set_ylim(0,5.8)
for ax in axes:ax.set_xticks(x,labels);ax.grid(axis='y',alpha=.2)
fig.suptitle(f"Same pixels, different complete recipes; n={comparison['common_physical_count']:,}, orientation n={comparison['common_orientation_count']:,}")
fig.savefig(out/'matched-pipeline-comparison.pdf');plt.close(fig)

pooled=m.read(analysis/'pooled-physical.json')
loss=m.read(pub/'reporting-correction-and-diagnostics.json')['windows']
fig,axes=plt.subplots(1,3,figsize=(12,3.5),constrained_layout=True)
for key in ('median','p95','p99'):axes[0].plot(m.STEPS,[pooled[str(s)]['held']['Q_source'][key] for s in m.STEPS],'-o',label=key)
axes[0].set(xlabel='Updates',ylabel='Held source Q relative error');axes[0].legend()
for key,label in [('source_major_error','major'),('source_minor_error','minor')]:
    axes[1].plot(m.STEPS,[pooled[str(s)]['held'][key]['mean'] for s in m.STEPS],'-o',label=label)
axes[1].set(xlabel='Updates',ylabel='Held sorted width MAE');axes[1].legend()
axes[2].plot([r['end'] for r in loss],[r['mean_excess'] for r in loss]);axes[2].set_yscale('log')
axes[2].set(xlabel='Updates',ylabel='Mean photometric excess\n(floor = sqrt(.001); 500-update windows)')
for ax in axes:ax.grid(alpha=.2)
fig.savefig(out/'corrected-recovery-trajectories.pdf');plt.close(fig)

z=m.numeric(batch/m.ARM/'step-10000/illumination.npz');truth=reference_map(z['directions'],f['lights']['L1'])
summary=m.read(analysis/'summary.json');gain=summary['illumination']['gain']
fig,axes=plt.subplots(1,3,figsize=(10,3),constrained_layout=True)
for ax,value,title in zip(axes,(truth,z['linear_RGB'],z['linear_RGB']*gain),('True L1','Estimated light','Gain-aligned (evaluation only)')):
    ax.imshow(np.clip(value/4,0,1)**(1/2.2));ax.set_title(title);ax.axis('off')
fig.suptitle('Identical display: linear RGB / 4, gamma 2.2; metrics use original radiometry')
fig.savefig(out/'illumination-comparison.pdf');plt.close(fig)

cohorts=m.read(pub/'pooled-geometry-cohorts.json');names=['normal_0_5','normal_5_15','normal_15_30','normal_30_181','invalid_common','excess']
fig,ax=plt.subplots(figsize=(9,3),constrained_layout=True)
ax.bar(np.arange(len(names)),[cohorts[n]['RGB']['RMSE']*1000 for n in names],color='#1874a5')
ax.set_xticks(np.arange(len(names)),['0–5°','5–15°','15–30°','>30°','Invalid common','Excess'])
for i,name in enumerate(names):ax.text(i,cohorts[name]['RGB']['RMSE']*1000+.6,f"n={cohorts[name]['RGB']['points']}",ha='center')
ax.set_ylabel('Estimated-light RGB RMSE × 1000');ax.grid(axis='y',alpha=.2)
fig.savefig(out/'geometry-error-cohorts.pdf');plt.close(fig)
print(out)
