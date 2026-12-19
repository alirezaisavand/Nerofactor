"""File-only diagnosis and validation-view evidence after the held convergence stop."""
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import report_sphere_stage2_joint as report
from experiments import analyze_sphere_stage2_reference as ref
from experiments import analyze_sphere_stage2_joint as joint
from experiments.sphere_stage2_material_inputs import material_labels
from benchmarks.donut_relighting_gate6_v1 import physical_axes
from benchmarks.bell_e11 import convergence,TOL
from infrastructure.signatures import require

p=report.plan
g=p.g
m=report.m
ARMS=p.ARMS


def quadrature_failure(root):
    folder=root/'N-A/held'
    r=g.read(folder/'receipt.json')
    require(r['status']=='failed' and r['error']=='SignatureError: Refined component/contrast absolute convergence failed',
            'Unexpected held failure')
    require(r['counters']['material_predictor_points']==r['counters']['shadow_directions']==0,'Receiving integration already started')
    rows={}
    captures={}
    for prefix,ns in (('base',(256,512)),('pixel-28218',(1024,2048))):
        arrays=[m.numeric(m.check(folder/f'oracle-10-{prefix}-{n}.npz',r['outputs'][f'oracle-10-{prefix}-{n}.npz'])) for n in ns]
        a,b=arrays
        np.testing.assert_array_equal(a['pixels'],b['pixels'])
        d=b['components']-a['components']
        failed=abs(d).max((1,2,3))>TOL['convergence_rgb_abs']
        rows[prefix]=dict(pixels=len(a['pixels']),grids=list(ns),absolute_failures=int(failed.sum()),
             maximum_absolute=float(abs(d).max()),per_light={light:{name:convergence(b['components'][:,i,j],a['components'][:,i,j])
             for j,name in enumerate(('diffuse','specular','RGB'))} for i,light in enumerate(('original','rotated'))})
        if len(a['pixels'])==1:
            rows[prefix].update(pixel_index=int(a['pixels'][0]),coarse=a['components'][0].tolist(),fine=b['components'][0].tolist(),
                 component_differences=d[0].tolist(),visibility_fractions=[float(a['visibility'][0]/ns[0]**2),float(b['visibility'][0]/ns[1]**2)])
        captures[prefix]=arrays
    require(rows['base']['absolute_failures']>32 and rows['pixel-28218']['absolute_failures']==1,'Failure replay differs')
    return dict(thresholds=dict(absolute=TOL['convergence_rgb_abs'],relative=TOL['convergence_relative_l2']),
                camera=10,rows=rows,work=r['counters'],receipt=g.item(folder/'receipt.json'),
                light_reload=r['light_reload'],host_container_absent=(root/'N-A/held-container-absent.txt').read_text().strip()),captures


def reference_validation(f):
    """Read the accepted camera-5 axial depth, world normals and RGB passes."""
    source=Path(f['reference_root']);analysis=Path(f['analysis_root'])
    seal=g.read(g.check(analysis/'seal.json',f['reference_seal']))
    g.check(source/'receipt.jsonl',seal['receipt'])
    r=next(json.loads(x) for x in (source/'receipt.jsonl').read_text().splitlines()
           if (json.loads(x)['camera'],json.loads(x)['light'],json.loads(x)['seed'])==(5,'original',0))
    folder=source/'original/0/0005'
    for name,item in r['files'].items():g.check(folder/name,item)
    read=lambda k:ref.read_case(source,'original',0,5,k)[1::4,1::4].astype(np.float64)
    depth=read('depth')[...,0].ravel()/2
    reader=Path(str(source)+'-normal-reader')
    g.check(reader,seal['normal_reader'])
    normal=np.frombuffer(subprocess.check_output([str(reader),str(folder/'normal-0005.exr')]),dtype='<f4').reshape(1080,1080,3)[1::4,1::4].reshape(-1,3).astype(np.float64)
    norm=np.linalg.norm(normal,axis=1)
    mask=(depth<5e8)&(depth>0)&(abs(norm-1)<1e-4)
    ys,xs=np.indices((270,270));source_ids=((4*ys+1)*1080+4*xs+1).ravel()
    pose,k=next((a,b) for c,a,b in p.pair.calibration() if c==5)
    origin,directions=p.pair.primary(pose,k,source_ids)
    pos=np.zeros_like(normal);pos[mask]=origin+(depth[mask]/(directions[mask]@pose[2,:3]))[:,None]*directions[mask]
    normal[mask]/=norm[mask,None]
    mask&=(normal*(-directions)).sum(1)>0
    diffuse=read('diffuse_color')*(read('diffuse_direct')+read('diffuse_indirect'))
    specular=read('glossy_color')*(read('glossy_direct')+read('glossy_indirect'))
    return dict(position=pos,normals=normal,mask=mask,rgb=np.stack((diffuse,specular,read('combined')),axis=2).reshape(-1,3,3))


def admitted_training(root,f):
    result={};arrays={};metrics={}
    for a in ARMS:
        folder=root/a/'Final-Ambient-Joint';r=g.read(folder/'recovery.json')
        require((root/a/'Final-Ambient-Joint-verification-exit-code.txt').read_text().strip()=='0'
                and r['status']=='complete' and r['optimizer_returns']==10000 and r['cleanup_verified'],
                'Unverified training history')
        name='step-10000/camera-5/materials.npz'
        arrays[a]=m.numeric(m.check(folder/name,r['outputs'][name]))
        metrics[a]=[g.read(m.check(folder/f'step-{s:05d}/metrics.json',r['outputs'][f'step-{s:05d}/metrics.json'])) for s in p.STEPS]
        result[a]=dict(initial=r['initial'],elapsed_seconds=r['elapsed_seconds'],resources=r['resources'],counters=r['counters'],
                       fitting_observations=f['receivers'][a]['fitting_observations'],validation=metrics[a][-1]['5'],
                       index_sha256=f['receivers'][a]['index_sha256'],receipt=g.item(folder/'recovery.json'))
    require(result['N-A']['initial']==result['T-A']['initial'],'Initial states differ')
    for key in ('sampling-tapes.jsonl','gaussian-tapes.jsonl'):
        files=[root/a/'Final-Ambient-Joint'/key for a in ARMS]
        hashes=[g.item(x) for x in files]
        with files[0].open('rb') as x,files[1].open('rb') as y:
            parity=[a==b for a,b in zip(x,y)]
        require(len(parity)==10000,'Incomplete sampling ledger')
        result[key]=dict(equivalent_rows=sum(parity),identities=hashes)
    return result,arrays,metrics


def validation_metrics(arrays,truth):
    mask=truth['mask'].copy()
    for a in ARMS:
        z=arrays[a];n=z['normal'].reshape(-1,3).astype(float);pos=z['position'].reshape(-1,3).astype(float)
        # Apply the already frozen shared correspondence and tangent eligibility.
        mask&=z['hit_mask'].ravel()&(np.linalg.norm(pos-truth['position'],axis=1)<=.02)
        i=np.flatnonzero(mask)
        labels=material_labels(pos[i],n[i]);mask[i]&=labels['eligible']
    ids=np.flatnonzero(mask);source=material_labels(truth['position'][ids],truth['normals'][ids]);ids=ids[source['eligible']]
    require(len(ids)>0,'No common validation correspondences')
    ref_fields={k:truth[k][ids] for k in ('position','normals')}
    points={};results={};predictions={}
    for a in ARMS:
        z=arrays[a];n=z['normal'].reshape(-1,3)[ids].astype(float);pos=z['position'].reshape(-1,3)[ids].astype(float)
        q=z['Q_tensor_direct'].reshape(-1,3,3)[ids]
        widths,axis,_=physical_axes(q,n)
        color=z['kd'].reshape(-1,3)[ids].astype(float);metal=z['metallic'].reshape(-1,1)[ids].astype(float)
        labels=material_labels(pos,n)
        fields=dict(normals=n,Q_world=q,axis=axis,widths_major_minor=widths,fixed_axis=labels['major'],color=color,metallic=metal)
        values=joint.physical(fields,ref_fields,np.arange(len(ids)),np.arange(len(ids)))
        values.update(normal_error=np.degrees(np.arccos(np.clip((n*ref_fields['normals']).sum(1),-1,1))),
                      position_error=np.linalg.norm(pos-ref_fields['position'],axis=1),metallicity=metal[:,0])
        render=np.stack([z[k].reshape(-1,3)[ids].astype(float) for k in ('linear_diffuse','linear_specular','linear_rgb')],axis=1)
        pred=joint.component_errors(render,truth['rgb'][ids])
        residual=render-truth['rgb'][ids]
        results[a]=dict(physical={k:report.distribution(v) for k,v in values.items() if k not in ('orientation','orientation_eligible')},
                base_color_mean=color.mean(0).tolist(),base_color_signed_bias=(color-labels['base_color']).mean(0).tolist(),
                native_vs_Cycles=pred,native_diffuse_specular_twice_inner_product=float(2*np.sum(residual[:,0]*residual[:,1])),
                individual_orientation=report.distribution(values['orientation'][values['orientation_eligible']]))
        points[a]=values;predictions[a]=render
    common=points['N-A']['orientation_eligible']&points['T-A']['orientation_eligible']
    for a in ARMS:results[a]['common_eligible_orientation']=report.distribution(points[a]['orientation'][common])
    return dict(camera=5,common_correspondences=len(ids),reference_unit_positive_support=int(truth['mask'].sum()),arms=results),ids,points,predictions


def illumination(root,f):
    hdr=np.load(g.check(Path(f['analysis_root'])/'hdr.npy',g.read(Path(f['analysis_root'])/'seal.json')['numeric_HDR']),allow_pickle=False)
    maps={};results={}
    for a in ARMS:
        r=g.read(root/a/'Final-Ambient-Joint/recovery.json');rows=[]
        for step in p.STEPS:
            name=f'step-{step:05d}/illumination.npz';z=m.numeric(m.check(root/a/'Final-Ambient-Joint'/name,r['outputs'][name]))
            target=ref.lookup_numpy(hdr,z['directions']);w=np.sqrt(np.sin((np.arange(target.shape[0])+.5)*np.pi/target.shape[0]))[:,None,None]
            x,y=z['linear_RGB']*w,target*w;gain=float(np.sum(x*y)/np.sum(x*x))
            rows.append(dict(step=step,raw=joint.score(x,y),aligned=joint.score(gain*x,y),gain=gain))
            if step==10000:maps.update({a:z['linear_RGB'],'HDR':target})
        results[a]=rows
    return results,maps


def figures(out,ids,points,pred,truth,light,maps,metrics,captures):
    report.style()
    fig,ax=plt.subplots(2,3,figsize=(10,6),layout='constrained')
    for a in ARMS:
        for plot,k,label in zip(ax.flat,('major_width','minor_width','ratio','Q_source','normal_error','orientation'),
                               ('Major width','Minor width','Width ratio','Transported Q error','Normal error (deg)','Eligible orientation (deg)')):
            x=points[a][k];x=x[points[a]['orientation_eligible']] if k=='orientation' else x
            x=np.sort(x);plot.plot(x,np.arange(1,len(x)+1)/len(x),label=a,color=report.COLORS[a]);plot.set(xlabel=label,ylabel='Empirical CDF')
    for plot,x in zip(ax.flat[:3],(.25/np.sqrt(.1),.25*np.sqrt(.1),10)):plot.axvline(x,color='black',ls='--',lw=1)
    ax.flat[0].legend();fig.suptitle('Validation camera 5: parameter-equivalent material and geometry diagnostics')
    fig.savefig(out/'validation-material-distributions.png');plt.close(fig)
    fig,ax=plt.subplots(3,3,figsize=(8,7.5),layout='constrained')
    for i,k in enumerate(('Diffuse','Specular','RGB')):
        for j,rgb in enumerate((truth['rgb'][ids,i],pred['N-A'][:,i],pred['T-A'][:,i])):
            image=np.full((270**2,3),.12);image[ids]=report.display(rgb)
            ax[i,j].imshow(image.reshape(270,270,3));ax[i,j].set_xticks([]);ax[i,j].set_yticks([])
            if i==0:ax[i,j].set_title(('Cycles reference','N-A native','T-A native')[j])
        ax[i,0].set_ylabel(k)
    fig.suptitle('Validation reconstruction, shared display compression; full-scene vs native direct-only')
    fig.savefig(out/'validation-rgb-components.png');plt.close(fig)
    fig,ax=plt.subplots(3,1,figsize=(8,7),layout='constrained')
    for plot,k in zip(ax,('HDR','N-A','T-A')):plot.imshow(report.display(maps[k]));plot.set_title(k);plot.set_axis_off()
    fig.savefig(out/'validation-illumination.png');plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(10,3.1),layout='constrained')
    for a in ARMS:
        ax[0].plot(p.STEPS,[x['5']['RGB_linear_RMSE'] for x in metrics[a]],'-o',color=report.COLORS[a],label=a)
        for j,k in enumerate(('raw','aligned'),1):ax[j].plot(p.STEPS,[x[k]['relative_L2'] for x in light[a]],'-o',color=report.COLORS[a],label=a)
    for plot,label in zip(ax,('Native validation RMSE','Raw HDR relative L2','Gain-aligned HDR relative L2')):plot.set(xlabel='Updates',ylabel=label)
    ax[0].legend();fig.savefig(out/'validation-trajectories.png');plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(8,3.5),layout='constrained')
    a,b=captures['base']
    for i,light_name in enumerate(('Original','Rotated')):
        data=abs(b['components'][:,i]-a['components'][:,i]).max((1,2));raster=np.full(1024,np.nan)
        raster[np.searchsorted(ref.held_panel(),a['pixels'])]=data
        image=ax[i].imshow(raster.reshape(32,32),vmin=0,vmax=.04,cmap='magma',interpolation='nearest');ax[i].set_title(light_name+' HDR')
        ax[i].set_axis_off();fig.colorbar(image,ax=ax[i],label='Maximum component grid difference')
    fig.suptitle('Failed Oracle camera 10 base-grid convergence (display clipped at .04)')
    fig.savefig(out/'oracle-quadrature-failure.png');plt.close(fig)


def main():
    root=p.OUTPUT;f,code=report.authenticate(root);require(code!=0,'Incomplete held phase required')
    out=p.ROOT/report.RESULT;require(out.is_dir(),'Original failure report missing')
    diagnosis,captures=quadrature_failure(root)
    training,arrays,metrics=admitted_training(root,f)
    truth=reference_validation(f)
    validation,ids,points,pred=validation_metrics(arrays,truth)
    light,maps=illumination(root,f)
    g.write(out/'offline-diagnosis.json',dict(training=training,oracle_failure=diagnosis,validation=validation,illumination=light,
        qualification='Exploratory validation camera 5, using saved Cycles depth and world normals. The frozen held evaluation remains incomplete.',
        additional_scientific_renders=0,additional_primary_rays=0,checkpoint_reads=0,optimizer_updates=0))
    figures(out,ids,points,pred,truth,light,maps,metrics,captures)
    print('File-only diagnosis and validation-view figures complete')


if __name__=='__main__':main()
