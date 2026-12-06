"""Build the Gate 30 publication package from verified numeric evidence only."""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from benchmarks import bell_nero_gate30 as gate
from experiments import bell_nero_gate30_evaluate as evaluation
from experiments.bell_tensor_gate16_v2 import reference_map

STEPS=(10000,100000)
LABELS=('NeRO 10k','NeRO 100k','Gate 23')
ROUTES={'third':'Unseen third light','L1':'True fitting light L1',
        'learned_direct':'Estimated outer light','native_full':'Native full learned light'}


def load(batch):
    frozen=batch/'freeze.json'
    f=gate.plan(gate.digest(frozen))
    approval=gate.read(batch/'authorization.json')
    assert approval==gate.authorization(f,approval['commit'],gate.digest(frozen))
    assert batch.resolve()==Path(f['output'])
    keys=('train','held-10000','held-100000','verify','host')
    assert all((batch/f'{k}-exit-code.txt').read_text().strip()=='0' for k in keys)
    assert all((batch/f'{k}-container-absent.txt').read_text().strip()=='absent' for k in keys[:3])
    analysis=batch/'analysis'
    v=gate.read(analysis/'verification.json')
    assert v['status']=='verified_official_stage2' and v['commit']==approval['commit']
    assert v['freeze_sha256']==gate.digest(frozen)
    assert v['authorization_sha256']==gate.digest(batch/'authorization.json')
    for n,identity in v['artifacts'].items():
        gate.check(analysis/n,identity)
    gate.check(batch/'train/receipt.json',v['training'])
    for s,x in v['held'].items():
        gate.check(batch/f'held-{s}/receipt.json',x)
    comparisons={s:gate.read(analysis/f'held-{s}-comparison.json') for s in STEPS}
    assert comparisons[10000]['light']['Gate23']==comparisons[100000]['light']['Gate23']
    return f,approval,v,comparisons


def view(value,scale=1):
    a=np.maximum(value/scale,0)
    return np.clip(np.where(a<=.0031308,12.92*a,1.055*a**(1/2.4)-.055),0,1)


def axes_grid(rows,columns,width,height):
    fig,axes=plt.subplots(rows,columns,figsize=(width,height),squeeze=False,constrained_layout=True)
    for ax in axes.flat:
        ax.set(xticks=[],yticks=[])
        for spine in ax.spines.values():
            spine.set_visible(False)
    return fig,axes


def raster(a,ids):
    return evaluation.raster(a,ids).reshape(128,128,*a.shape[1:])


def write_csv(path,rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    path.write_bytes(gzip.compress(buf.getvalue().encode(),mtime=0))


def known(b,f,c):
    a=evaluation.numbers(evaluation.input_path(f,'gate23',f'held/camera-{c}.npz'))
    x=evaluation.numbers(evaluation.input_path(f,'gate23',f'Final-Ambient-Joint/step-10000/camera-{c}/materials.npz'))
    _,l,t=evaluation.truth_fields(f,c)
    n=[evaluation.numbers(b/f'held-{s}/native-{c}.npz') for s in STEPS]
    z=[evaluation.numbers(b/f'held-{s}/camera-{c}.npz') for s in STEPS]
    return a,x,l,t,n,z


def reconstruct(b,f,out):
    cameras=f['splits']['held_view_nvs']
    fig,axes=axes_grid(len(cameras),4,8.5,8.6)
    for j,c in enumerate(cameras):
        _,project,_,truth,native,_=known(b,f,c)
        l1=truth['L1']
        xx=[raster(l1['components'][1,:,0,2],l1['pixels']),
            *(n['full'][:,2].reshape(128,128,3) for n in native),project['linear_rgb'].reshape(128,128,3)]
        for i,value in enumerate(xx):
            axes[j,i].imshow(view(value))
        axes[j,0].set_ylabel(f'View {c}',fontsize=8)
    for ax,title in zip(axes[0],('Oracle L1 reference',*LABELS)):
        ax.set_title(title,fontsize=9)
    fig.suptitle('Native full learned-light reconstruction',fontsize=11)
    fig.savefig(out/'native-reconstruction.pdf')
    plt.close(fig)


def materials(b,f,out):
    c=f['splits']['held_view_nvs'][0]
    _,project,l,_,n,_=known(b,f,c)
    fig,axes=axes_grid(2,4,8.5,4.45)
    ids=l['pixel_indices']
    colors=[raster(l['color'],ids),*(raster(x['albedo'],x['pixels']) for x in n),
            project['kd'].reshape(128,128,3)]
    metal=[raster(l['metallic'].ravel(),ids),*(raster(x['metallic'].ravel(),x['pixels']) for x in n),
           project['metallic'].reshape(128,128)]
    masks=[raster(np.ones(len(ids),bool),ids),*(raster(np.ones(len(x['pixels']),bool),x['pixels']) for x in n),
           project['hit_mask'].reshape(128,128)]
    cmap=plt.get_cmap('viridis').copy()
    cmap.set_bad('#bcbcbc')
    for i,(rgb,m,mask) in enumerate(zip(colors,metal,masks)):
        displayed=view(rgb)
        displayed[~mask]=.73
        axes[0,i].imshow(displayed)
        tile=axes[1,i].imshow(np.ma.array(m,mask=~mask),cmap=cmap,vmin=0,vmax=1)
    for ax,title in zip(axes[0],('Oracle truth',*LABELS)):
        ax.set_title(title,fontsize=9)
    axes[0,0].set_ylabel('Base color',fontsize=8)
    axes[1,0].set_ylabel('Metallicity',fontsize=8)
    fig.colorbar(tile,ax=axes[1,:],label='Metallicity',shrink=.67)
    fig.suptitle(f'Scalar material maps · held view {c}',fontsize=11)
    fig.savefig(out/'scalar-materials.pdf')
    plt.close(fig)


def environment(b,f,out):
    group='Final-Ambient-Joint/step-10000/illumination.npz'
    project=evaluation.numbers(evaluation.input_path(f,'gate23',group))
    maps=[reference_map(project['directions'],f['lights']['L1'])]
    maps.extend(evaluation.numbers(b/f'held-{s}/illumination.npz')['linear_RGB'] for s in STEPS)
    maps.append(project['linear_RGB'])
    fig,axes=axes_grid(4,2,8.0,6.7)
    scale=4.
    for j,(title,map_) in enumerate(zip(('True fitting L1',*LABELS),maps)):
        axes[j,0].imshow(view(map_,scale))
        error=np.sqrt(np.mean((map_-maps[0])**2,axis=-1))
        image=axes[j,1].imshow(error,vmin=0,vmax=1,cmap='magma')
        axes[j,0].set_ylabel(title,fontsize=8)
    axes[0,0].set_title('Outer RGB · common display white = 4',fontsize=9)
    axes[0,1].set_title('Linear RGB RMSE to true L1',fontsize=9)
    fig.colorbar(image,ax=axes[:,1],shrink=.6,extend='max')
    fig.savefig(out/'outer-illumination.pdf')
    plt.close(fig)


def diagnostics(batch,f,comparisons):
    from benchmarks.bell_geometry_gate10_v1 import paired_surface

    result={}
    for step,report in comparisons.items():
        metallic=[]
        alpha=[]
        residuals={'NeRO':[],'Gate23':[]}
        for camera in f['splits']['held_view_nvs']:
            ref,_,truth=evaluation.truth_fields(f,camera)
            p=evaluation.numbers(evaluation.input_path(f,'gate23',f'held/camera-{camera}-support.npz'))
            a=evaluation.numbers(evaluation.input_path(f,'gate23',
                f'Final-Ambient-Joint/step-10000/camera-{camera}/materials.npz'))
            native=evaluation.numbers(batch/f'held-{step}/native-{camera}.npz')
            pix=native['pixels']
            hit=evaluation.raster(np.ones(len(pix),bool),pix)
            _,matched=paired_surface(dict(hit=ref['hit'],position=ref['positions'],normal=ref['normals'],depth=ref['depth']),
                dict(hit=hit,position=evaluation.raster(native['position'],pix),
                     normal=evaluation.raster(native['normal'],pix),depth=evaluation.raster(native['depth'],pix)),
                ref['directions'])
            use=matched['valid']&evaluation.raster(p['true_defined'],p['pixels'])
            metallic.append(evaluation.raster(native['metallic'].ravel(),pix)[use])
            alpha.append(evaluation.raster(native['alpha'].ravel(),pix)[use])
            target=evaluation.raster(truth['L1']['components'][1,:,0],truth['L1']['pixels'])
            project=np.stack([a[k].reshape(-1,3) for k in ('linear_diffuse','linear_specular','linear_rgb')],axis=1)
            residuals['NeRO'].append(native['full'][use]-target[use])
            residuals['Gate23'].append(project[use]-target[use])
        metallic=np.concatenate(metallic)
        alpha=np.concatenate(alpha)
        q=(.05,.5,.95)
        stats={method:{} for method in residuals}
        for method,values in residuals.items():
            v=np.concatenate(values)
            d,s=v[:,0].ravel(),v[:,1].ravel()
            assert len(v)==len(metallic)
            stats[method]['native_diffuse_specular_residual_cosine']=float(d@s/(np.linalg.norm(d)*np.linalg.norm(s)))
            scores={(r['route'],r['scope']):r['residual_squared_sum'] for r in report['pooled']
                    if r['method']==method and r['component']=='RGB'}
            stats[method]['missing_excess_invalid_fraction_of_full_raster_RGB_SSE']={
                route:sum(scores[route,f'{method}_{scope}'] for scope in ('missing','excess','invalid_common'))
                    /scores[route,'full_joint_defined'] for route in ('third','native_full')}
        result[str(step)]=dict(common_valid=len(metallic),NeRO_metallic_ge_0_98=int((metallic>=.98).sum()),
            NeRO_metallic_p05_median_p95=np.quantile(metallic,q).tolist(),
            NeRO_GGX_alpha_p05_median_p95=np.quantile(alpha,q).tolist(),
            NeRO_perceptual_roughness_p05_median_p95=np.quantile(np.sqrt(alpha),q).tolist(),methods=stats)
    return result


def republish(batch,out):
    f,auth,v,compare=load(batch)
    out.mkdir(parents=True,exist_ok=False)
    analysis=batch/'analysis'
    for s in STEPS:
        path=analysis/f'held-{s}-third.pdf'
        (out/f'held-{s}-third.pdf').write_bytes(path.read_bytes())
    reconstruct(batch,f,out)
    materials(batch,f,out)
    environment(batch,f,out)
    ledger={}
    primary_records=['authorization.json','freeze.json','mesh-derivation.json','image-id.txt','tmux-server.pid',
                     'host-console.txt','host-exit-code.txt','train/receipt.json','train-console.txt',
                     'verify-console.txt','verify-exit-code.txt','analysis/verification.json','analysis/work-and-runtime.json']
    for label in ('train','held-10000','held-100000'):
        primary_records.extend((f'{label}-exit-code.txt',f'{label}-container-absent.txt',f'{label}-container.cid'))
        if label!='train':
            primary_records.extend((f'{label}/receipt.json',f'{label}-console.txt'))
    for name in primary_records:
        ledger[name]=gate.item(batch/name)
    phases={name:gate.read(batch/f'{name}/receipt.json') for name in ('train','held-10000','held-100000')}
    for label,receipt in phases.items():
        source=batch/f'{label}/receipt.json'
        (out/f'{label}-receipt.json.gz').write_bytes(gzip.compress(source.read_bytes(),mtime=0))
    for n in ('mesh-derivation.json','authorization.json'):
        (out/n).write_bytes((batch/n).read_bytes())
    for n in ('verification.json','work-and-runtime.json'):
        (out/n).write_bytes((analysis/n).read_bytes())
    gate.write(out/'execution-manifest.json',dict(protocol=gate.PROTOCOL,root=str(batch),commit=auth['commit'],
        freeze_sha256=auth['freeze_sha256'],authorization=ledger['authorization.json'],external=ledger))
    for s in STEPS:
        source=analysis/f'held-{s}-comparison.json'
        (out/source.with_suffix('.json.gz').name).write_bytes(gzip.compress(source.read_bytes(),mtime=0))
    row=[]
    for step,report in compare.items():
        for c,camera in report['cameras'].items():
            for method,methods in camera['scores'].items():
                for route,scopes in methods.items():
                    for scope,components in scopes.items():
                        for component,stats in components.items():
                            row.append(dict(comparison_step=step,camera=c,method=method,route=route,
                                            scope=scope,component=component,**stats))
            for method,scopes in camera['native_sRGB'].items():
                for scope,stats in scopes.items():
                    row.append(dict(comparison_step=step,camera=c,method=method,route='native_sRGB',
                                    scope=scope,component='RGB',**stats))
    write_csv(out/'per-camera.csv.gz',row)
    gate.write(out/'compensation-diagnostics.json',diagnostics(batch,f,compare))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    republish(args.batch,args.output)
