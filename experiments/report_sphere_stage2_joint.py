"""Publication report from the frozen Sphere Stage-II numeric captures only."""
import json
from pathlib import Path
from shutil import copyfile
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import sphere_stage2_joint_plan as plan
from experiments import analyze_sphere_stage2_joint as joint
from experiments import analyze_sphere_stage2_reference as reference
from experiments.analyze_bell_material_geometry_gate13 import distribution
from experiments.sphere_stage2_material_inputs import material_labels
from infrastructure.signatures import require

COMMIT='7d4c7957ead8750723107cc6adbac23dfa0b33d2'
FREEZE='e98f7ef9548a1357eaf46d14f13f7392985c6b07b17b973e91a9524a6410c958'
AUTH='9fe95be9bc872e0b7d3eaaf2475a33551a567767512de04468540be2212cd128'
RESULT='docs/results/anisotropic_geometry/stage2-ambient-joint-pair-v1'
ARMS=plan.ARMS
COLORS={'N-A':'#b35c36','T-A':'#247c87'}
g=plan.g
m=joint.m


def authenticate(root):
    f=plan.frozen(plan.ROOT/plan.FREEZE,FREEZE)
    require(root==Path(f['output']) and g.digest(root/'freeze.json')==FREEZE
            and g.digest(root/'authorization.json')==AUTH
            and g.read(root/'authorization.json')==plan.authorization(f,COMMIT,FREEZE),
            'Foreign Stage-II execution')
    return f,int((root/'host-exit-code.txt').read_text())


def execution_manifest(root,f,out,code):
    """Retain native receipts and durable lifecycle evidence, including failed phases."""
    inventory={}
    for arm,phase in plan.PHASES:
        folder=root/arm/phase
        if phase=='Final-Ambient-Joint' and not folder.exists():
            folder=root/arm/'fitting-worker'/phase
        receipt=folder/('recovery.json' if phase=='Final-Ambient-Joint' else 'receipt.json')
        report=receipt if receipt.exists() else folder/'progress.json'
        info={}
        for file in (root/arm).glob(phase+'-*code.txt'):
            info[file.name]=file.read_text().strip()
        absent=root/arm/(phase+'-container-absent.txt')
        if absent.exists():info['container_absent']=absent.read_text().strip()
        if report.exists():
            r=g.read(report)
            require(r.get('commit')==COMMIT and r.get('freeze_sha256')==FREEZE
                    and r.get('authorization_sha256')==AUTH,'Foreign phase receipt')
            copyfile(report,out/f'{arm}-{phase}-{report.name}')
            info.update(receipt=g.item(report),receipt_path=str(report),status=r.get('status'),
                        counters=r.get('counters'),error=r.get('error'),elapsed_seconds=r.get('elapsed_seconds'))
        ledger=folder/'training.jsonl'
        if ledger.exists():
            with ledger.open() as stream:info['optimizer_rows']=sum(1 for line in stream if line.endswith('\n'))
        log=root/arm/(phase+'-console.txt')
        if log.exists():info['console']=g.item(log)
        inventory[f'{arm}/{phase}']=info
    for name in ('authorization.json','host-exit-code.txt','image-id.txt','tmux-server.pid','host-console.txt'):
        copyfile(root/name,out/name)
    manifest=dict(protocol=f['protocol'],commit=COMMIT,freeze_sha256=FREEZE,authorization_sha256=AUTH,
                  source_output=str(root),host_exit_code=code,phases=inventory,
                  output_bytes=sum(p.stat().st_size for p in root.rglob('*') if p.is_file()))
    if (root/'summary.json').exists():manifest['frozen_summary']=g.item(root/'summary.json')
    if code==0:
        histories=[root/a/'Final-Ambient-Joint' for a in ARMS]
        pair=dict(initial_equal=g.read(histories[0]/'initial.json')==g.read(histories[1]/'initial.json'))
        for name in ('sampling-tapes.jsonl','gaussian-tapes.jsonl'):
            identities=[g.item(h/name) for h in histories]
            with (histories[0]/name).open('rb') as x,(histories[1]/name).open('rb') as y:
                equal=[i for i,(a,b) in enumerate(zip(x,y)) if a==b]
            pair[name]=dict(equal_rows=len(equal),identities=identities,all_equal=identities[0]==identities[1])
        pair['photometric_indices']={a:g.item(h/'photometric-indices.u32le') for a,h in zip(ARMS,histories)}
        manifest['paired_sampling']=pair
    g.write(out/'execution-manifest.json',manifest)
    return manifest


def common_captures(root,f,summary):
    """Use exactly the frozen common support and physical-coordinate convention."""
    analysis=Path(f['analysis_root'])
    seal=g.read(g.check(analysis/'seal.json',f['reference_seal']))
    rows={a:[] for a in ARMS}
    camera_panels={}
    for c in plan.pair.HELD:
        oracle=m.numeric(root/'N-A/held'/f'view-{c}.npz')
        ref=m.numeric(root/'N-A/held'/f'oracle-{c}.npz')
        truth=m.numeric(g.check(analysis/'held-truth'/f'{c}.npz',seal['held_numeric'][f'{c}.npz']))
        fields={a:m.numeric(root/a/'held'/f'material-{c}.npz') for a in ARMS}
        maps={a:m.numeric(root/a/'held'/f'camera-{c}.npz') for a in ARMS}
        ids=oracle['pixel_indices']
        for a,z in fields.items():
            ids=np.intersect1d(ids,z['pixel_indices'][z['fixed_defined']],assume_unique=True)
        ids=np.intersect1d(ids,truth['pixel_indices'][truth['original_foreground']&truth['rotated_foreground']],assume_unique=True)
        require(len(ids)==summary['coverage'][str(c)]['common'],'Frozen common support differs')
        o=np.searchsorted(oracle['pixel_indices'],ids)
        q=np.searchsorted(truth['pixel_indices'],ids)
        source=oracle['position'][o]
        labels=material_labels(source,oracle['normals'][o])
        panels=dict(ids=ids,oracle=ref['components'][1,o],Cycles=truth['original_components'][q],
                    Cycles_rotated=truth['rotated_components'][q])
        for a,z in fields.items():
            i=np.searchsorted(z['pixel_indices'],ids)
            v=joint.physical(z,oracle,i,o)
            dots=(z['normals'][i]*oracle['normals'][o]).sum(1)
            v.update(normal_error=np.degrees(np.arccos(np.clip(dots,-1,1))),
                     displacement=np.linalg.norm(z['position'][i]-source,axis=1),
                     radial_bias=np.linalg.norm(z['position'][i],axis=1)-np.linalg.norm(source,axis=1),
                     lower=source[:,2]<0,color=z['color'][i],color_bias=z['color'][i]-labels['base_color'],
                     metallic=z['metallic'][i,0],camera=np.full(len(ids),c))
            rows[a].append(v)
            panels[a]=maps[a]['components'][1,i]
        camera_panels[c]=panels
    values={a:{k:np.concatenate([r[k] for r in rows[a]]) for k in rows[a][0]} for a in ARMS}
    return values,camera_panels


def supplemental(root,f,values,summary):
    hdr=np.load(Path(f['analysis_root'])/'hdr.npy',allow_pickle=False)
    result={}
    for a,v in values.items():
        groups={}
        for name,sel in (('all',np.ones(len(v['lower']),bool)),('lower',v['lower']),('upper',~v['lower'])):
            groups[name]=dict(count=int(sel.sum()),**{k:distribution(v[k][sel]) for k in
                ('Q_source','Q_receiving','normal_error','displacement','radial_bias','major_width','minor_width','ratio','metallic','color_mae')})
        associations={}
        for x in ('normal_error','displacement','radial_bias'):
            for y in ('Q_source','ratio','color_mae'):
                value=spearmanr(v[x],v[y]).statistic if len(v[x])>1 else np.nan
                associations[f'{x}__{y}']=float(value) if np.isfinite(value) else None
        cancellation={}
        for route,values_by_component in summary['arms'][a]['Beckmann_HDR_only'].items():
            d,s,t=(values_by_component[k]['SSE'] for k in ('diffuse','specular','RGB'))
            cross=t-d-s
            cancellation[route]=dict(diffuse_squared=d,specular_squared=s,total_squared=t,
                                      twice_inner_product=cross,cosine=cross/(2*np.sqrt(d*s)) if d*s else None)
        trajectory=[]
        for step in plan.STEPS:
            z=m.numeric(root/a/'Final-Ambient-Joint'/f'step-{step:05d}/illumination.npz')
            truth=reference.lookup_numpy(hdr,z['directions'])
            weight=np.sqrt(np.sin((np.arange(truth.shape[0])+.5)*np.pi/truth.shape[0]))[:,None,None]
            x,y=z['linear_RGB']*weight,truth*weight
            gain=float(np.sum(x*y)/np.sum(x*x))
            trajectory.append(dict(step=step,raw=joint.score(x,y),aligned=joint.score(gain*x,y),gain=gain))
        result[a]=dict(groups=groups,descriptive_rank_correlations=associations,light_trajectory=trajectory,
                       base_color_mean=v['color'].mean(0).tolist(),base_color_signed_bias=v['color_bias'].mean(0).tolist(),
                       metallic=distribution(v['metallic']),component_residual_interaction=cancellation)
    return result


def style():
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                        'figure.dpi':150,'savefig.dpi':180,'axes.labelsize':10})


def display(rgb):
    # Shared display-only compression, preserving the numeric radiometry of scores.
    x=np.maximum(rgb,0);x=x/(1+x)
    return np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)


def lattice(ids,rgb):
    panel=reference.held_panel()
    result=np.full((len(panel),3),.13)
    result[np.searchsorted(panel,ids)]=display(rgb)
    return result.reshape(32,32,3)


def figures(root,f,summary,extra,values,panels,out):
    style()
    fig,axes=plt.subplots(2,3,figsize=(11,6.3),layout='constrained')
    for a in ARMS:
        v=values[a];label=a;color=COLORS[a]
        for ax,key,xlabel in zip(axes.flat[:3],('major_width','minor_width','ratio'),('Major width','Minor width','Width ratio')):
            x=np.sort(v[key]);ax.plot(x,np.arange(1,len(x)+1)/len(x),label=label,color=color)
            ax.set(xlabel=xlabel,ylabel='Empirical CDF')
        for ax,key,xlabel in zip(axes.flat[3:5],('Q_source','color_mae'),('Relative transported Q error','Base-color MAE')):
            x=np.sort(v[key]);ax.plot(x,np.arange(1,len(x)+1)/len(x),color=color,label=label);ax.set(xlabel=xlabel,ylabel='Empirical CDF')
        e=v['orientation'][v['orientation_eligible']];e=np.sort(e)
        axes.flat[5].plot(e,np.arange(1,len(e)+1)/len(e),color=color,label=f'{a} (n={len(e)})')
    for ax,x in zip(axes.flat[:3],(.25/np.sqrt(.1),.25*np.sqrt(.1),10)):
        ax.axvline(x,color='#222222',ls='--',lw=1,label='Authored GGX parameter')
    axes.flat[5].set(xlabel='Eligible director error (degrees)',ylabel='Empirical CDF')
    axes.flat[0].legend(fontsize=8);axes.flat[5].legend(fontsize=8)
    fig.suptitle('Fixed-endpoint material recovery on common qualified held support')
    fig.savefig(out/'material-distributions.png');plt.close(fig)

    cams=list(plan.pair.HELD)[::4]
    fig,ax=plt.subplots(len(cams)*2,5,figsize=(10.5,2*len(cams)*2),layout='constrained')
    titles=('Fixed Oracle','N-A recovered','T-A recovered','N-A fixed material','T-A fixed material')
    for i,c in enumerate(cams):
        p=panels[c]
        for j,light in enumerate(('Original HDR','Rotated HDR')):
            row=2*i+j
            images=(p['oracle'][:,j,2],p['N-A'][:,j+1,2],p['T-A'][:,j+1,2],p['N-A'][:,j+3,2],p['T-A'][:,j+3,2])
            for k,x in enumerate(images):
                ax[row,k].imshow(lattice(p['ids'],x),interpolation='nearest');ax[row,k].set_xticks([]);ax[row,k].set_yticks([])
                if row==0:ax[row,k].set_title(titles[k],fontsize=9)
            ax[row,0].set_ylabel(f'{c}\n{light}',fontsize=8)
    fig.suptitle('Independent Beckmann HDR-only RGB (shared display compression, common support)')
    fig.savefig(out/'held-relighting.png');plt.close(fig)

    p=panels[cams[len(cams)//2]]
    fig,axes=plt.subplots(4,5,figsize=(10.8,8.2),layout='constrained')
    for light in range(2):
        for comp,name in enumerate(('Diffuse','Specular')):
            row=2*light+comp
            oracle=p['oracle'][:,light,comp]
            for col,x in enumerate((oracle,p['N-A'][:,1+light,comp],p['T-A'][:,1+light,comp])):
                axes[row,col].imshow(lattice(p['ids'],x),interpolation='nearest')
            errors=[np.linalg.norm(p[a][:,1+light,comp]-oracle,axis=1) for a in ARMS]
            scale=max(max(x.max() if len(x) else 0. for x in errors),1e-12)
            for col,x in enumerate(errors,3):
                field=np.full(1024,np.nan);field[np.searchsorted(reference.held_panel(),p['ids'])]=x
                image=axes[row,col].imshow(field.reshape(32,32),vmin=0,vmax=scale,cmap='magma',interpolation='nearest')
            fig.colorbar(image,ax=axes[row,3:],fraction=.05,label='Linear RGB residual norm')
            axes[row,0].set_ylabel(('Original' if light==0 else 'Rotated')+'\n'+name)
    for i,title in enumerate(('Oracle','N-A','T-A','N-A error','T-A error')):axes[0,i].set_title(title)
    for ax in axes.flat:ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle(f'Independent component recovery, camera {cams[len(cams)//2]}')
    fig.savefig(out/'component-relighting.png');plt.close(fig)

    fig,ax=plt.subplots(len(cams),5,figsize=(10.5,2.1*len(cams)),layout='constrained')
    for i,c in enumerate(cams):
        p=panels[c]
        images=(p['Cycles'][:,2],p['N-A'][:,0,2],p['T-A'][:,0,2],p['Cycles_rotated'][:,2],p['oracle'][:,1,2])
        for j,x in enumerate(images):
            ax[i,j].imshow(lattice(p['ids'],x),interpolation='nearest');ax[i,j].set_xticks([]);ax[i,j].set_yticks([])
            if i==0:ax[i,j].set_title(('Cycles original','N-A estimated','T-A estimated','Cycles rotated','Oracle HDR rotated')[j],fontsize=9)
        ax[i,0].set_ylabel(str(c))
    fig.suptitle('Full-scene Cycles target versus direct-only reconstructions; different transport models')
    fig.savefig(out/'scene-reconstruction.png');plt.close(fig)

    hdr=np.load(Path(f['analysis_root'])/'hdr.npy',allow_pickle=False)
    fig,axes=plt.subplots(3,1,figsize=(8,8),layout='constrained')
    for i,a in enumerate(ARMS):
        z=m.numeric(root/a/'Final-Ambient-Joint/step-10000/illumination.npz')
        if i==0:
            axes[0].imshow(display(reference.lookup_numpy(hdr,z['directions'])));axes[0].set_title('True HDR component')
        axes[i+1].imshow(display(z['linear_RGB']));axes[i+1].set_title(f"{a} estimated light, raw L2 {summary['arms'][a]['light']['raw']['relative_L2']:.3f}")
    for ax in axes:ax.set_axis_off()
    fig.savefig(out/'illumination.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8,3.1),layout='constrained')
    for a in ARMS:
        z=extra[a]['light_trajectory']
        for ax,k in zip(axes,('raw','aligned')):
            ax.plot([r['step'] for r in z],[r[k]['relative_L2'] for r in z],'-o',color=COLORS[a],label=a)
            ax.set(xlabel='Optimizer updates',ylabel=f'{k.capitalize()} HDR relative L2')
    axes[0].legend();fig.savefig(out/'illumination-trajectory.png');plt.close(fig)

    fig,axes=plt.subplots(2,3,figsize=(11,6.2),layout='constrained')
    for a in ARMS:
        folder=root/a/'Final-Ambient-Joint'
        rows=[json.loads(x) for x in (folder/'training.jsonl').read_text().splitlines()]
        step=np.array([r['completed_updates'] for r in rows]);require(len(step)==10000,'Incomplete history')
        for ax,k in zip(axes.flat[:3],('RGB_loss','material_prior','diffuse_white_prior')):
            y=np.array([r[k] for r in rows]);ax.plot(step.reshape(-1,100).mean(1),y.reshape(-1,100).mean(1),color=COLORS[a],label=a)
            ax.set(xlabel='Optimizer updates',ylabel=k.replace('_',' '))
        for ax,k in zip(axes.flat[3:5],('mx_mean','my_mean')):
            y=np.array([r[k] for r in rows]);ax.plot(step.reshape(-1,100).mean(1),y.reshape(-1,100).mean(1),color=COLORS[a],label=a)
            ax.set(xlabel='Optimizer updates',ylabel=k.replace('_',' '))
        rms=[g.read(folder/f'step-{s:05d}/metrics.json')['5']['RGB_linear_RMSE'] for s in plan.STEPS]
        axes.flat[5].plot(plan.STEPS,rms,'-o',color=COLORS[a],label=a)
    axes.flat[5].set(xlabel='Optimizer updates',ylabel='Native validation RGB RMSE');axes.flat[0].legend()
    fig.suptitle('Training and validation trajectories (100-update means)')
    fig.savefig(out/'trajectories.png');plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    for a in ARMS:
        v=values[a]
        for ax,k,label in zip(axes,('normal_error','displacement'),('Signed-normal angular error (degrees)','Position error (scene units)')):
            ax.scatter(v[k],v['Q_source'],s=5,alpha=.25,color=COLORS[a],label=a,rasterized=True)
            ax.set(xlabel=label,ylabel='Transported Q relative error')
    axes[0].legend();fig.suptitle('Descriptive associations on common qualified held observations')
    fig.savefig(out/'geometry-associations.png');plt.close(fig)


def report_text(summary,extra,manifest):
    rows=summary['arms'];n,t=(rows[a] for a in ARMS)
    lines=['# Sphere matched Stage-II material and illumination recovery','',
           'Both fresh Final-Ambient-Joint histories completed exactly 10,000 updates. All mandatory native and file-only checks passed. The primary comparison uses the authenticated N-A and T-A receiving meshes, the same acquisition and material recipe, and geometry-dependent fitting support.','',
           '## Material recovery','',
           '| Common qualified support | N-A | T-A |','|---|---:|---:|']
    for key,title,stat in [('Q_source','Transported Q median','median'),('Q_source','Transported Q p95','p95'),('Q_source','Transported Q p99','p99'),('Q_receiving','Receiving Q median','median'),('major_width','Major width median','median'),('minor_width','Minor width median','median'),('major_bias','Major signed bias mean','mean'),('minor_bias','Minor signed bias mean','mean'),('ratio','Width ratio median','median'),('geometric_mean','Geometric mean width median','median'),('gap','Normalized gap median','median'),('color_mae','Base-color MAE mean','mean'),('metallic_bias','Metallic signed bias mean','mean')]:
        lines.append(f"| {title} | {n['physical'][key][stat]:.5f} | {t['physical'][key][stat]:.5f} |")
    for k,title in [('individual_orientation','Individual eligible'),('common_eligible_orientation','Common eligible')]:
        x,y=n['physical'][k],t['physical'][k]
        lines.append(f"| {title} count | {x['count']} | {y['count']} |")
        if x['count'] and y['count']:
            lines.append(f"| {title} angle p95 (degrees) | {x['p95']:.3f} | {y['p95']:.3f} |")
    lines+=['',f"The common physical support contains {sum(v['common'] for v in summary['coverage'].values()):,} camera/pixel observations. The source GGX major/minor parameters are .79057/.07906 with ratio 10. Equal Beckmann parameters need not reproduce the GGX lobe, multiple scattering, or components. Width and tensor errors are parameter-equivalent diagnostics. The experiment does not establish calibrated material recovery across different BRDF families.",'',
            '## Independent rendering and diffuse/specular separation','',
            '| HDR-only route | N-A RGB RMSE | T-A RGB RMSE | N-A diffuse | T-A diffuse | N-A specular | T-A specular |','|---|---:|---:|---:|---:|---:|---:|']
    for k,title in [('fixed_geometry_original','Fixed geometry original'),('fixed_geometry_rotated','Fixed geometry rotated'),('recovered_original','Recovered original'),('recovered_rotated','Recovered rotated'),('estimated','Estimated versus fixed Oracle original')]:
        x,y=n['Beckmann_HDR_only'][k],t['Beckmann_HDR_only'][k]
        lines.append('| '+title+' | '+' | '.join(f'{v[c]["RMSE"]:.5f}' for c in ('RGB','diffuse','specular') for v in (x,y))+' |')
    lines+=['','The fixed-material routes use identical authored parameter-equivalent Beckmann material and HDR lighting, isolating the receiving-surface and visibility discrepancy. Recovered-material routes include the consequences of Stage-II fitting. The novel-light comparison uses the held rotated HDR. The full Cycles scene includes a local point emitter and indirect transport and is reported as a separate cross-model comparison.','',
           '| Cross-model RGB comparison | N-A RMSE | T-A RMSE |','|---|---:|---:|']
    for k in ('estimated_vs_Cycles_original','HDR_original_vs_Cycles_original','HDR_rotated_vs_Cycles_rotated'):
        lines.append(f"| {k.replace('_',' ')} | {n['Cycles_full_scene_discrepancy'][k]['RMSE']:.5f} | {t['Cycles_full_scene_discrepancy'][k]['RMSE']:.5f} |")
    def change(key):
        x,y=(rows[a]['Beckmann_HDR_only'][key]['RGB']['RMSE'] for a in ARMS)
        return 100*(y-x)/x if x else 0.
    q_change=100*(t['physical']['Q_source']['median']/n['physical']['Q_source']['median']-1)
    lines+=['',f"T-A changes median transported tensor error by {q_change:+.2f}%, original-light fixed-material RGB RMSE by {change('fixed_geometry_original'):+.2f}%, and rotated-light fixed-material RGB RMSE by {change('fixed_geometry_rotated'):+.2f}%. The corresponding recovered-material RGB changes are {change('recovered_original'):+.2f}% and {change('recovered_rotated'):+.2f}%. Negative changes favor T-A under the indicated comparison."]
    fixed_better=all(change(k)<0 for k in ('fixed_geometry_original','fixed_geometry_rotated'))
    recovered_better=all(change(k)<0 for k in ('recovered_original','recovered_rotated'))
    physical_better=q_change<0 and t['physical']['Q_source']['p95']<n['physical']['Q_source']['p95']
    if fixed_better and recovered_better and physical_better:
        interpretation='The fixed-material, physical tensor and recovered relighting comparisons consistently favor the T-A receiving geometry in this development experiment.'
    elif fixed_better:
        interpretation='T-A improves both fixed-material geometry controls. The physical tensor and recovered relighting metrics have mixed outcomes, so the improvement in geometric transport does not establish a corresponding improvement in the recovered material field.'
    else:
        interpretation='The fixed-material controls do not consistently favor T-A. Interpret the recovered field using the actual held physical and relighting metrics, alongside the earlier geometry results.'
    lines+=['',interpretation,'',
        '| Original-HDR RGB residual contribution | N-A | T-A |','|---|---:|---:|']
    for i,k in enumerate(('Geometry squared norm','Material squared norm','Light squared norm')):
        lines.append(f"| {k} | {n['residual_interactions']['RGB']['squared_norms'][i]:.5g} | {t['residual_interactions']['RGB']['squared_norms'][i]:.5g} |")
    for i,k in enumerate(('Twice geometry–material inner product','Twice geometry–light inner product','Twice material–light inner product')):
        lines.append(f"| {k} | {n['residual_interactions']['RGB']['twice_inner_products'][i]:.5g} | {t['residual_interactions']['RGB']['twice_inner_products'][i]:.5g} |")
    lines+=['','The interaction terms quantify constructive and cancelling residuals along the frozen sequence of material and illumination substitutions.']
    lines+=['','## Illumination and geometry associations','',
           '| Metric | N-A | T-A |','|---|---:|---:|']
    for k in ('raw','aligned'):
        lines.append(f"| HDR light relative L2 ({k}) | {n['light'][k]['relative_L2']:.5f} | {t['light'][k]['relative_L2']:.5f} |")
    lines.append(f"| Evaluation-only global gain | {n['light']['gain']:.5f} | {t['light']['gain']:.5f} |")
    for k in ('normal_error','displacement'):
        x,y=(extra[a]['groups']['all'][k]['p95'] for a in ARMS)
        lines.append(f'| Common {k.replace("_"," ")} p95 | {x:.5f} | {y:.5f} |')
    for a in ARMS:
        x=extra[a]
        lines+=['',f"{a} mean RGB base-color parameters are {np.round(x['base_color_mean'],5).tolist()}, with signed bias {np.round(x['base_color_signed_bias'],5).tolist()}. Its metallicity mean is {x['metallic']['mean']:.5f}. The descriptive geometry/Q rank correlations are {x['descriptive_rank_correlations']['normal_error__Q_source']} for angular error and {x['descriptive_rank_correlations']['displacement__Q_source']} for displacement. Lower-hemisphere observations number {x['groups']['lower']['count']}. The recovered rotated-HDR diffuse/specular residual cross term is {x['component_residual_interaction']['recovered_rotated']['twice_inner_product']:.5g}."]
    lines+=['','These are repeated held-view observations of a single scene and seed. Association statistics are descriptive. The geometry-derived fitting pools differ slightly, and the light model cannot reproduce finite-source parallax or Cycles indirect transport. Held native versus independent reference errors are not interchangeable.','',
           '## Execution and evidence','',
           f"Native training time was {n['training_seconds']/60:.2f} min for N-A and {t['training_seconds']/60:.2f} min for T-A. Total preserved output was {manifest['output_bytes']/1024**3:.3f} GiB. Both histories retain the fixed 10k endpoint and five fresh owned roundtrips. The individual receipts give actual work, quadrature, compatibility, resource and cleanup counters.",'',
           f"The paired initializer identities agree: {manifest['paired_sampling']['initial_equal']}. The uniform sampling ledgers agree at {manifest['paired_sampling']['sampling-tapes.jsonl']['equal_rows']:,}/10,000 updates, and Gaussian ledgers agree at {manifest['paired_sampling']['gaussian-tapes.jsonl']['equal_rows']:,}/10,000 updates. Each photometric index stream follows its frozen geometry-specific inventory. Identical random inputs can generate different incident directions as material predictions evolve.",'',
           '[Material distributions](material-distributions.png) · [Independent held relighting](held-relighting.png) · [Component relighting](component-relighting.png) · [Scene comparisons](scene-reconstruction.png) · [Illumination](illumination.png) · [Illumination trajectory](illumination-trajectory.png) · [Trajectories](trajectories.png) · [Geometry associations](geometry-associations.png)','','[Frozen numerical analysis](summary.json) · [Supplemental metrics](supplemental.json) · [Execution manifest](execution-manifest.json)']
    return '\n'.join(lines)+'\n'


def main():
    root=plan.OUTPUT
    out=plan.ROOT/RESULT
    f,code=authenticate(root)
    require(not out.exists(),'Fresh result directory required')
    out.mkdir(parents=True)
    manifest=execution_manifest(root,f,out,code)
    if code:
        lines=['# Sphere Stage-II incomplete execution','',f'Host exit code {code}. The frozen batch stopped on a mandatory failure. Preserve the captured native receipts and partial evidence. No automatic retry was performed.','']
        for phase,r in manifest['phases'].items():
            if r:lines.append(f'- {phase}: {r.get("status","host lifecycle only")}, {r.get("error") or "see receipt"}')
        lines+=['','## Host console tail','', '```text',*(root/'host-console.txt').read_text().splitlines()[-60:],'```']
        (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
        if (root/'summary.json').exists():copyfile(root/'summary.json',out/'partial-summary.json')
        return
    summary=g.read(root/'summary.json')
    require(set(summary['arms'])==set(ARMS),'Incomplete frozen summary')
    copyfile(root/'summary.json',out/'summary.json')
    values,panels=common_captures(root,f,summary)
    extra=supplemental(root,f,values,summary)
    g.write(out/'supplemental.json',extra)
    figures(root,f,summary,extra,values,panels,out)
    (out/'RESULTS.md').write_text(report_text(summary,extra,manifest))


if __name__=='__main__':
    main()
