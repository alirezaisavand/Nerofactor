"""Describe an authenticated Bear extension from saved maps and receipts."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from benchmarks.bear_gate31 import srgb_decode
from benchmarks.bell_nero_gate29 import check, read, write
from experiments.analyze_bear_gate31 import pool_photo
from experiments.analyze_bear_initialization_gate32 import capture_references
from experiments.analyze_bear_material_100k import rows
from experiments.bear_gate31_adapters import APPEARANCE_SIZE
from experiments.bear_gate31_native import ARM, image, numeric
from experiments.prepare_bear_material_100k import ORIGINAL_BATCH
from infrastructure.signatures import require


SCALARS=('major_width','minor_width','anisotropy_gap','metallic')
PARTS=('tray_floor','tray_inner_walls','tray_rim','bear_body','ambiguous_or_other')


def distribution(values):
    x=np.asarray(values,dtype=float)
    require(np.isfinite(x).all(),'Nonfinite descriptive distribution')
    return dict(count=len(x),mean=np.mean(x,axis=0).tolist() if len(x) else None,
                p05_median_p95=np.quantile(x,[.05,.5,.95],axis=0).tolist() if len(x) else None)


def load_array(root, verifier, name):
    return numeric(check(root/name,verifier['artifacts'][name]))


def state_light(root, verifier, directory):
    return load_array(root,verifier,f'{directory}/illumination.npz')


def solid_angle_light(a,b):
    np.testing.assert_array_equal(a['directions'],b['directions'])
    angular_weight=np.sin((np.arange(128)+.5)/128*np.pi)[:,None,None]
    rgb=[z['linear_RGB'].astype(float) for z in (a,b)]
    means=[np.sum(x*angular_weight,axis=(0,1))/(angular_weight.sum()*x.shape[1]) for x in rgb]
    def energy(u,v):
        return float(np.sum(u*v*angular_weight))
    scale=energy(rgb[0],rgb[1])/energy(rgb[1],rgb[1])
    def quantiles(map_rgb):
        flat=map_rgb.reshape(-1,3)
        w=np.broadcast_to(angular_weight[...,0],map_rgb.shape[:2]).ravel()
        result=[]
        for channel in flat.T:
            order=np.argsort(channel)
            cum=np.cumsum(w[order])
            result.append(np.interp(cum[-1]*np.array([.05,.5,.95,.99]),cum,channel[order]).tolist())
        return result
    values=[dict(mean=x.tolist(),channel_peak=y.max((0,1)).tolist(),
                 channel_p05_median_p95_p99=quantiles(y),fixed_preview_clipped_channels=int((y>1).sum()))
            for x,y in zip(means,rgb)]
    change=rgb[1]-rgb[0]
    aligned=scale*rgb[1]-rgb[0]
    return dict(endpoint=values,mean_channel_ratio_100k_over_10k=(means[1]/means[0]).tolist(),
                gain_100k_to_10k=scale,relative_field_change=np.sqrt(energy(change,change)/energy(rgb[0],rgb[0])),
                gain_aligned_field_change=np.sqrt(energy(aligned,aligned)/energy(rgb[0],rgb[0])))


def per_camera_metrics(result):
    by_camera={}
    for camera,old in result['appearance_10k']['per_camera'].items():
        new=result['appearance_100k']['per_camera'][camera]
        require(old['support']==new['support'],'Held scoring support changed')
        a,b=pool_photo([old]),pool_photo([new])
        metrics=('PSNR_sRGB_unit','SSIM','linear_RMSE','linear_relative_L2')
        by_camera[camera]={k:dict(endpoint_10k=a[k],endpoint_100k=b[k],
            delta_100k_minus_10k={name:b[k][name]-a[k][name] if None not in (a[k][name],b[k][name]) else None
                                for name in metrics}) for k in a}
    return by_camera


def photo_region(row, region, alpha, mask, gt, rendered):
    inventory=region&alpha
    use=inventory&mask
    row['reference_photo_pixels']+=int(inventory.sum())
    row['compared_pixels']+=int(use.sum())
    linear=srgb_decode(gt)
    for field,z in zip(('10k','100k'),rendered):
        diff=z['linear_rgb'][use].astype(float)-linear[use]
        display=np.clip(z['srgb'][use],0,1)-gt[use]/255.
        row[field]['linear_SSE']+=float(np.square(diff).sum())
        row[field]['sRGB_SSE']+=float(np.square(display).sum())


def major_axes(maps,use):
    # Same major-axis choice as write_view. Atan2 handles near-parallel directors
    # without amplifying the rounding in the archived float32 projectors.
    chart_major=maps['mx'][use]>=maps['my'][use]
    return 2*np.where(chart_major,maps['tangents'][use],maps['bitangents'][use]).astype(float)-1


def director_change(x,y):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(x,y),axis=1),abs(np.einsum('ni,ni->n',x,y))))


def training_blocks(batch,manifests):
    log='Final-Ambient-Joint/training.jsonl'
    names=('RGB_loss','material_prior','diffuse_white_prior','kd_mean','metallic_mean','mx_mean','my_mean')
    intervals=[]
    with_history=((ORIGINAL_BATCH,manifests[0],'material'),(batch,manifests[1],'continuation'))
    for root,verified,stage in with_history:
        path=f'{stage}/{log}'
        trace=rows(check(root/path,verified['artifacts'][path]))
        for start in range(0,len(trace),2000):
            block=trace[start:start+2000]
            intervals.append(dict(first=block[0]['completed_updates'],last=block[-1]['completed_updates'],
                means={k:np.mean([r[k] for r in block],axis=0).tolist() for k in names}))
    return intervals


def collect(batch,out,region_plan):
    old=ORIGINAL_BATCH
    manifests=[read(root/'verification.json') for root in (old,batch)]
    require(all(v['status']=='complete' for v in manifests)
            and (batch/'host-exit-code.txt').read_text().strip()=='0'
            and (batch/'verify-exit-code.txt').read_text().strip()=='0',
            'Wait for the completed frozen Bear material verifier')
    result=read(check(batch/'analysis/results.json',manifests[1]['results']))
    require(result['replay']['passed'] and result['checkpoint_reads']==8,'Detached Bear material results')
    f=read(batch/'freeze.json')
    g=read(region_plan)
    views=capture_references(g)
    parent=f['extension']['original']['geometry']
    held_input=Path(parent['geometry_audit'])/'held-input'
    pools=[dict.fromkeys(('kd',*SCALARS)) for _ in (old,batch)]
    components=[{'sums':np.zeros((3,3)),'se_sse':np.zeros(3)} for _ in (old,batch)]
    pools=[{k:[] for k in p} for p in pools]
    regions={k:dict(reference_photo_pixels=0,compared_pixels=0,
                    **{s:dict(linear_SSE=0.,sRGB_SSE=0.) for s in ('10k','100k')}) for k in PARTS}
    orientation=[]
    elig=np.zeros((2,2),dtype=int)
    displays={}
    pairs={}
    for name,camera in g['bear']['split']['held_view_nvs']:
        def files(leaf):
            return [load_array(root,verifier,f'held/{camera}-learned/{leaf}')
                    for root,verifier in zip((old,batch),manifests)]
        mats=files('materials.npz')
        recon=files('rgb-and-support.npz')
        use=recon[0]['shaded']
        np.testing.assert_array_equal(use,recon[1]['shaded'])
        for a in mats:
            np.testing.assert_array_equal(a['hit_mask'],use)
        axes=[major_axes(m,use) for m in mats]
        eligible=[m['anisotropy_gap'][use,0]>=.1 for m in mats]
        common=eligible[0]&eligible[1]
        for i in (0,1):
            for j in (0,1):
                elig[i,j]+=int(((eligible[0]==bool(i))&(eligible[1]==bool(j))).sum())
        x,y=[p[common] for p in axes]
        theta=director_change(x,y)
        orientation.append(theta)
        pairs[str(camera)]=dict(shaded=int(use.sum()),eligible_10k=int(eligible[0].sum()),
                                eligible_100k=int(eligible[1].sum()),common_eligible=int(common.sum()),
                                unoriented_director_change_degrees=distribution(theta))
        for field,part,a,z in zip(pools,components,mats,recon):
            for key,store in field.items():
                store.append(a[key][use])
            for i,key in enumerate(('linear_rgb','linear_diffuse','linear_specular')):
                part['sums'][i]+=np.sum(z[key][use],dtype=float,axis=0)
            part['se_sse']+=np.sum(np.square(z['standard_error'][use],dtype=float),axis=(0,2))
        alpha_path=held_input/'held_view_nvs/mask'/Path(name).with_suffix('.png')
        with Image.open(alpha_path) as im:
            h,w=APPEARANCE_SIZE
            alpha=np.asarray(im).reshape(h,2,w,2).mean(axis=(1,3))>=128
        gt=image(held_input/'held_view_nvs/rgb'/name,APPEARANCE_SIZE)
        for k in PARTS:
            region=views[str(camera)][3][k].reshape(APPEARANCE_SIZE)
            photo_region(regions[k],region,alpha,use,gt,recon)
        if camera in (5,35,65):
            displays[camera]=(gt,use,mats,recon)
    n=sum(p['shaded'] for p in pairs.values())
    for region in regions.values():
        den=3*region['compared_pixels']
        region['missing_shaded_inside_region_and_photo']=region['reference_photo_pixels']-region['compared_pixels']
        for x in ('10k','100k'):
            a=region[x]
            a['linear_RMSE']=float(np.sqrt(a['linear_SSE']/den)) if den else None
            a['PSNR_sRGB_unit']=float(-10*np.log10(a['sRGB_SSE']/den)) if den and a['sRGB_SSE'] else None
    original_dir=f'material/{ARM}/step-10000'
    fresh_dir=f'continuation/{ARM}/step-100000'
    light=[state_light(root,manifest,key) for root,manifest,key in
           zip((old,batch),manifests,(original_dir,fresh_dir))]
    record=dict(scope='Saved fields and matched shaded pixels. Scan-region classes are assigned by same-pixel reference ray.',
        held_per_camera=per_camera_metrics(result), scans_and_historical_alpha=regions,
        endpoint_distributions={key:{name:distribution(np.concatenate(values)) for name,values in pool.items()}
                                for key,pool in zip(('10k','100k'),pools)},
        axis_eligibility=dict(threshold=.1,shaded=n,both=int(elig[1,1]),lost=int(elig[1,0]),gained=int(elig[0,1]),
                              neither=int(elig[0,0]),unoriented_director_change_degrees=distribution(np.concatenate(orientation)),
                              per_camera=pairs),
        components={key:dict(mean_RGB_diffuse_specular=(c['sums']/n).tolist(),
                             integration_SE_RMS_RGB_diffuse_specular=np.sqrt(c['se_sse']/(3*n)).tolist())
                    for key,c in zip(('10k','100k'),components)},illumination=solid_angle_light(*light),
        training_block_means=training_blocks(batch,manifests),
        replay_numeric_rows_exact=rows(batch/f'replay/{ARM}/training.jsonl')==
                read(Path('docs/results/publication_gate32/bear-material-100k-preparation/parent-metadata.json'))
                ['replay_witnesses']['scalar_rows'])
    write(out/'matched-material-comparison.json',record)
    figures(out,displays,light)


def figures(out,displays,light):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(6,8,figsize=(16,11),layout='constrained')
    labels=('Photograph','Prediction','Absolute sRGB error','Linear base color','Metallicity','Major width','Minor width','Width gap')
    for row,(camera,(gt,use,mats,recon)) in enumerate(sorted(displays.items())):
        for endpoint in (0,1):
            m,z=mats[endpoint],recon[endpoint]
            rgb=np.clip(z['srgb'],0,1)
            error=np.ma.array(np.abs(rgb-gt/255.).mean(-1),mask=~use)
            values=(gt,rgb,error,np.clip(m['kd'],0,1),m['metallic'][...,0],m['major_width'][...,0],
                    m['minor_width'][...,0],m['anisotropy_gap'][...,0])
            for column,(ax,value) in enumerate(zip(axes[2*row+endpoint],values)):
                cmap='magma' if column==2 else 'viridis'
                im=ax.imshow(value,cmap=cmap,vmin=0,vmax=.6 if column==2 else 1)
                ax.set_xticks([]);ax.set_yticks([])
                if column==0:
                    ax.set_ylabel(f'{camera} · {("10k","100k")[endpoint]}')
                if row==endpoint==0:
                    ax.set_title(labels[column])
                if row==2 and endpoint==1 and column in (2,7):
                    fig.colorbar(im,ax=axes[:,column],shrink=.53)
    fig.savefig(out/'bear-rgb-material-comparison.pdf',dpi=180)
    plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(8,4.6),layout='constrained')
    for i,z in enumerate(light):
        rgb=z['linear_RGB']
        axes[i,0].imshow(np.clip(rgb,0,1)**(1/2.2))
        lum=np.sum(rgb*np.array([.2126,.7152,.0722]),axis=-1)
        im=axes[i,1].imshow(np.log10(np.maximum(lum,.01)),cmap='magma',vmin=-2,vmax=2)
        axes[i,0].set_ylabel(('10k','100k')[i])
    for ax in axes.flat:
        ax.set_xticks([]);ax.set_yticks([])
    axes[0,0].set_title('Fixed-exposure RGB preview')
    axes[0,1].set_title('Log₁₀ linear luminance')
    fig.colorbar(im,ax=axes[:,1],shrink=.8)
    fig.savefig(out/'bear-learned-light-comparison.pdf',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--region-plan',type=Path,
                        default=Path('docs/protocols/BEAR_INITIALIZATION_GATE32_V3.freeze.json'))
    args=parser.parse_args()
    collect(args.batch,args.output,args.region_plan)
