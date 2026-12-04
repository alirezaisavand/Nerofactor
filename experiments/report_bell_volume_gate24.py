"""Replay captured reductions and compare matched native validation rays."""
from pathlib import Path

import numpy as np
from PIL import Image

from benchmarks import bell_volume_gate24 as b
from experiments.evaluate_bell_tensor_appearance_gate24 import distribution, numeric

MASS=.1
GATES=(.05,.1,.5,.9)
EPS=1e-7


def transmittance(alpha):
    prefix=np.cumprod(1-alpha+EPS,axis=1)
    return np.concatenate([np.ones_like(prefix[:,:1]),prefix[:,:-1]],axis=1)


def normalized(weights, values):
    mass=weights.sum(1)
    return np.divide((weights*values).sum(1),mass,out=np.full(len(mass),np.nan),where=mass>=MASS)


def unit(grad):
    return grad/np.maximum(np.linalg.norm(grad,axis=-1,keepdims=True),1e-12)


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=5e-6,atol=2e-6)


def depth_mechanisms(a):
    z,mid,alpha,inner=(a[k] for k in ('z_vals','mid_z_vals','alpha','inner_mask'))
    n=len(z)
    b.require(z.shape==mid.shape==alpha.shape==inner.shape==(n,160) and inner.dtype==bool and
              all(np.isfinite(a[k]).all() for k in ('z_vals','mid_z_vals','alpha','weights','weights_inner','weights_outer')) and
              np.all((alpha>=0)&(alpha<=1)) and (np.diff(z,axis=1)>=0).all(),'Invalid sample inventory')
    close(mid,z+a['dists']*.5)
    close(a['points'],a['origins'][:,None]+mid[:,:,None]*a['directions'][:,None])
    close(a['alpha_inner'],alpha*inner)
    close(a['alpha_outer'],alpha*~inner)
    wt,wi,wo=(a[k] for k in ('weights','weights_inner','weights_outer'))
    tf,ti,to=(transmittance(a[k]) for k in ('alpha','alpha_inner','alpha_outer'))
    close(wt,alpha*tf)
    close(wi,a['alpha_inner']*ti)
    close(wo,a['alpha_outer']*to)
    # Epsilon is present even at zero-alpha slots in the native cumprod.
    outer_to_inner=np.where(inner,1,(1-alpha.astype(float)+EPS)/(1+EPS))
    attenuation=np.concatenate((np.ones((n,1)),np.cumprod(outer_to_inner,axis=1)[:,:-1]),axis=1)
    full_inner=wt*inner
    close(full_inner,wi*attenuation)
    inner_part=(full_inner*z).sum(1)
    outer_part=(wt*~inner*z).sum(1)
    depth=a['native_depth'].ravel()
    close(depth,(wt*z).sum(1))
    close(depth,inner_part+outer_part)
    close(a['validation_depth'].ravel(),depth)
    close(a['validation_points'],a['origins']+depth[:,None]*a['directions'])
    close(a['native_acc'].ravel(),wt.sum(1))
    close(a['native_fg_acc'].ravel(),wi.sum(1))
    for name,w,samples in [('ray_rgb',wt,'sampled_color'),('fg_rgb',wi,'sampled_inner'),('bg_rgb',wo,'sampled_outer')]:
        close(a['native_'+name],(w[:,:,None]*a[samples]).sum(1))
    display=a['validation_inner_mask'].ravel()
    radius=np.linalg.norm(a['validation_points'],axis=1)
    b.require(np.array_equal(display[radius<1-2e-6],np.ones((radius<1-2e-6).sum(),bool)) and
              not display[radius>1+2e-6].any(),'Native sphere display gate differs')
    close(a['native_normal'],(unit(a['validation_gradients'])+1)*.5*display[:,None])
    mass=wi.sum(1)
    known=mass>=MASS
    peak=wi.argmax(1)
    peak_mass=wi[np.arange(n),peak]
    peak_fraction=np.divide(peak_mass,mass,out=np.full(n,np.nan),where=known)
    quantile=wi.cumsum(1)
    lo=(quantile<.05*mass[:,None]).sum(1).clip(0,159)
    hi=(quantile<.95*mass[:,None]).sum(1).clip(0,159)
    spread=mid[np.arange(n),hi]-mid[np.arange(n),lo]
    # Distinguish spread from separated peaks using a fixed prominence proxy.
    peaks=inner & (wi>0) & (wi>=np.pad(wi,((0,0),(1,0)))[:,:-1]) & (wi>np.pad(wi,((0,0),(0,1)))[:,1:])
    alternative=(peaks&(wi>=.1*peak_mass[:,None])&
                 (np.abs(mid-mid[np.arange(n),peak,None])>=.02)).any(1)&known
    b.require(a['inner_sdf'].shape==(int(inner.sum()),) and
              a['inner_gradient'].shape==(int(inner.sum()),3) and
              a['inner_inv_s'].shape==a['inner_sdf'].shape and
              a['outer_density'].size==int((~inner).sum()) and
              all(np.isfinite(a[k]).all() for k in ('inner_sdf','inner_gradient','inner_inv_s','outer_density',
                                                   'validation_sdf','validation_gradients')),
              'Incomplete or nonfinite sample capture')
    sdf=np.full(z.shape,np.nan,np.float32)
    sdf[inner]=a['inner_sdf']
    crossings=((sdf[:,:-1]>1e-5)&(sdf[:,1:]<-1e-5)).sum(1)
    return dict(full_depth=depth,full_normalized_depth=normalized(wt,z),
                inner_numerator=inner_part,outer_numerator=outer_part,
                full_inner_depth=normalized(full_inner,z),independent_inner_depth=normalized(wi,z),
                peak_index=peak,dominant_depth=np.where(known,z[np.arange(n),peak],np.nan),
                dominant_midpoint=np.where(known,mid[np.arange(n),peak],np.nan),
                inner_full_mass=full_inner.sum(1),outer_full_mass=(wt*~inner).sum(1),
                independent_outer_mass=wo.sum(1),peak_fraction=peak_fraction,
                midpoint_spread_90=np.where(known,spread,np.nan),secondary_peak=alternative,
                inner_sdf_samples=sdf,sampled_descending_sdf_crossings=crossings,
                attenuation=attenuation,full_transmittance=tf,inner_transmittance=ti,outer_transmittance=to)


def diagnostic_normals(a,d):
    native=a['native_normal']
    display=a['validation_inner_mask'].ravel()
    fg=a['native_fg_acc'].ravel()
    estimates={'native_display':np.where(display[:,None],native*2-1,np.nan),
               'mesh':np.where(np.isfinite(a['mesh_depth'])[:,None],a['mesh_normal'],np.nan)}
    for t in GATES:
        estimates[f'native_fg_gate_{t}']=np.where((display&(fg>=t))[:,None],native*2-1,np.nan)
    for k in ('independent_inner_depth','dominant_midpoint'):
        mask=np.isfinite(d[k]);g=a[k+'_gradient'];p=a[k+'_positions']
        b.require((np.isfinite(g).all(1)==mask).all() and (np.isfinite(a[k+'_sdf'])==mask).all() and
                  (np.isfinite(p).all(1)==mask).all(),'Invalid alternative gradient support')
        if k=='dominant_midpoint':
            close(p[mask],a['points'][mask,d['peak_index'][mask]])
        else:
            close(p[mask],a['origins'][mask]+a['directions'][mask]*d[k][mask,None])
        estimates[k]=unit(g)
    return estimates


def dist(values):
    v=np.asarray(values)
    return distribution(v[np.isfinite(v)])


def normal_error(n,mesh):
    valid=(np.linalg.norm(n,axis=1)>1e-12)&(np.linalg.norm(mesh,axis=1)>1e-12)
    return np.where(valid,np.degrees(np.arccos(np.clip((unit(n)*unit(mesh)).sum(1),-1,1))),np.nan)


def jpeg_audit(a,path,layout):
    image=np.asarray(Image.open(path).convert('RGB'))
    normal=np.clip(a['native_normal']*255,0,255).astype(np.uint8)
    scalar=np.clip(a['native_fg_acc'].ravel()*255,0,255).astype(np.uint8)
    y,x=np.divmod(a['pixels'],32)
    def difference(row,col,target):
        error=np.abs(image[y+row*32,x+col*32].astype(float)-target)
        return dict(MAE=float(error.mean()),p95=float(np.quantile(error,.95)),within_16=float((error<=16).mean()))
    colors=difference(*layout['normal'],normal)
    tiles={f'{row},{col}':difference(row,col,scalar[:,None]) for row,col in layout['opacity_candidates']}
    ranked=sorted(tiles,key=lambda k:tiles[k]['MAE'])
    distinctive=scalar.max()-scalar.min()>=128
    candidate=ranked[0] if distinctive and tiles[ranked[0]]['MAE']<=20 and (
        tiles[ranked[1]]['MAE']-tiles[ranked[0]]['MAE']>=10) else None
    return dict(normal=colors,opacity_candidates=tiles,best_supported_archive_opacity_tile=candidate,
                pinned_exporter_opacity_tile=layout['fg_acc'],
                mode='raw native display code versus archived decoded JPEG')


def case_summary(a,d,estimates,cohorts):
    displayed=a['validation_inner_mask'].ravel()
    bright=a['native_normal'].max(1)*255>=96
    fg=a['native_fg_acc'].ravel()
    hit=np.isfinite(a['mesh_depth'])
    estimates_depth=('full_depth','full_normalized_depth','full_inner_depth','independent_inner_depth','dominant_depth','dominant_midpoint')
    result={}
    for name,ids in {'all':a['pixels'],**cohorts}.items():
        use=np.isin(a['pixels'],ids)
        back=use&~a['oracle_hit']&displayed&bright
        mass=d['outer_full_mass']+d['inner_full_mass']
        outer_driven=(d['outer_full_mass']>.5*mass)&(mass>=MASS)
        numerator=d['outer_numerator']>d['inner_numerator']
        native_off=np.abs(a['validation_sdf'])>.01
        result[name]=dict(points=int(use.sum()),mesh_hits=int((use&hit).sum()),
            displayed=int((use&displayed).sum()),background_bright=int(back.sum()),
            background_bright_mesh_miss=int((back&~hit).sum()),
            oracle_background_mesh_hits=int((use&~a['oracle_hit']&hit).sum()),
            low_fg_outer_mass_and_numerator_dominant=int((back&~hit&(fg<MASS)&outer_driven&numerator).sum()),
            foreground_mass_mesh_miss=int((back&~hit&(fg>=MASS)).sum()),
            all_foreground_mass_on_oracle_background_mesh_miss=int((use&~a['oracle_hit']&~hit&(fg>=MASS)).sum()),
            gate_retained_bright_background={str(t):int((back&(fg>=t)).sum()) for t in GATES},
            large_native_sdf_concentrated_foreground=int((use&displayed&native_off&(d['peak_fraction']>=.5)).sum()),
            separated_foreground_peak=int((use&d['secondary_peak']).sum()),
            any_sampled_sdf_crossing=int((use&(d['sampled_descending_sdf_crossings']>0)).sum()),
            fg_acc=dist(fg[use]),native_sdf=dist(a['validation_sdf'][use&displayed]),
            native_sdf_on_displayed_mesh_misses=dist(a['validation_sdf'][back&~hit]),
            native_gradient_norm=dist(np.linalg.norm(a['validation_gradients'][use&displayed],axis=1)),
            outer_full_mass=dist(d['outer_full_mass'][use]),outer_numerator=dist(d['outer_numerator'][use]),
            inner_numerator=dist(d['inner_numerator'][use]),
            inner_attenuation_ratio=dist(np.divide(d['inner_full_mass'],fg,out=np.full(len(fg),np.nan),where=fg>=MASS)[use]),
            midpoint_spread_90=dist(d['midpoint_spread_90'][use]),
            depth_defined={k:int(np.isfinite(d[k][use]).sum()) for k in estimates_depth},
            depth_shift_from_native_on_displayed_mesh_misses={
                k:dist((d[k]-d['full_depth'])[back&~hit]) for k in estimates_depth[1:]},
            depth_to_mesh_absolute={k:dist(np.abs(d[k]-a['mesh_depth'])[use]) for k in estimates_depth},
            depth_to_mesh={k:dist((d[k]-a['mesh_depth'])[use]) for k in estimates_depth},
            normal_angle={k:dist(normal_error(v,estimates['mesh'])[use]) for k,v in estimates.items()},
            retained_normals={k:int(np.isfinite(v[use]).all(1).sum()) for k,v in estimates.items()},
            alternative_field={k:dict(SDF=dist(a[k+'_sdf'][use]),
                                      gradient_norm=dist(np.linalg.norm(a[k+'_gradient'][use],axis=1)))
                               for k in ('independent_inner_depth','dominant_midpoint')})
    return result


def plot_normals(root,records,f):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=('native_display','native_fg_gate_0.1','independent_inner_depth','dominant_midpoint','mesh')
    fig,axes=plt.subplots(4,6,figsize=(9.5,6),constrained_layout=True)
    for i,(case,row) in enumerate(records.items()):
        archived=np.asarray(Image.open(f['cases'][case]['jpeg']).convert('RGB'))
        axes[i,0].imshow(archived[:32,64:96],interpolation='nearest')
        axes[i,0].set_ylabel(case)
        for j,name in enumerate(names,1):
            value=row['normal_'+name]
            valid=np.isfinite(value).all(1)
            raster=np.full((32*32,3),.17)
            raster[row['pixels'][~valid]]=0
            raster[row['pixels'][valid]]=np.clip((value[valid]+1)*.5,0,1)
            axes[i,j].imshow(raster.reshape(32,32,3),interpolation='nearest')
        for ax in axes[i]:ax.set(xticks=[],yticks=[])
    for ax,title in zip(axes[0],('Archived JPEG','Native','Opacity ≥ .1','Inner depth','Dominant midpoint','Mesh ray')):
        ax.set_title(title,fontsize=9)
    fig.supxlabel('Gray outside the selected rays. Black on a selected ray marks undefined or gated normals.',fontsize=9)
    fig.savefig(root/'diagnostic-normals.pdf');plt.close(fig)


def verify(f,args):
    root=Path(f['output'])
    b.host_inputs(f)
    totals=dict.fromkeys(f['limits'],0)
    tables={};records={};paired={}
    for name in b.CASES:
        case=f['cases'][name];out=root/name
        r=b.read(out/'receipt.json')
        b.require((out/'exit-code.txt').read_text().strip()=='0' and
                  (out/'container-absent.txt').read_text().strip()=='absent' and
                  r['case']==name and r['protocol']==b.PROTOCOL and r['commit']==args.commit and
                  r['freeze_sha256']==args.freeze_sha256 and r['authorization_sha256']==args.authorization_sha256 and
                  r['status']=='complete' and r['cleanup_verified'] and r['inputs']==case['inputs'] and
                  r['network_sha256']==case['network_sha256'] and
                  r['plugin']==f['jit_cache']['nvdiffrast_plugin/nvdiffrast_plugin.so'] and
                  all(r['runtime'][k]==v for k,v in case['arithmetic'].items()) and
                  all(r['exporter_layout'][k]==f['layout'][k] for k in ('normal','fg_acc')),
                  'Missing or detached diagnostic case')
        b.require(set(r['work'])==set(totals) and all(0<=v<=f['per_case_limits'][k] for k,v in r['work'].items()),
                  'Unexpected case accounting')
        b.require(r['work']['rays']==len(case['pixels']) and r['work']['renders']==r['work']['checkpoint_loads']==1 and
                  r['work']['sample_slots']==160*len(case['pixels']), 'Incomplete case workload')
        for k,v in r['work'].items():totals[k]+=v
        a=numeric(b.check(out/'capture.npz',r['capture']))
        ref=numeric(Path(case['host_paths']['rays.npz']))
        pixels=a['pixels']
        np.testing.assert_array_equal(pixels,case['pixels'])
        for k in ('origins','directions'):
            np.testing.assert_allclose(a[k],ref[k][pixels],atol=2e-6,rtol=0)
        np.testing.assert_array_equal(a['mesh_depth'],ref[case['mesh_prefix']+'_depth'][pixels])
        np.testing.assert_array_equal(a['mesh_normal'],ref[case['mesh_prefix']+'_normal'][pixels])
        np.testing.assert_array_equal(a['oracle_hit'],ref['oracle_hit'].ravel()[pixels])
        d=depth_mechanisms(a)
        estimates=diagnostic_normals(a,d)
        tables[name]=dict(summary=case_summary(a,d,estimates,case['cohorts']),
                          jpeg=jpeg_audit(a,Path(case['jpeg']),f['layout']), work=r['work'],
                          wall_seconds=r['wall_seconds'],max_rss_bytes=r['max_rss_bytes'])
        arrays=dict(pixels=pixels,mesh_depth=a['mesh_depth'],fg_acc=a['native_fg_acc'].ravel(),
                    field_sdf=a['validation_sdf'],field_gradient=a['validation_gradients'],
                    **d,**{f'normal_{k}':v for k,v in estimates.items()})
        np.savez_compressed(out/'derived.npz',**arrays)
        records[name]=arrays
    b.require(all(totals[k]<=f['limits'][k] for k in totals) and totals['checkpoint_loads']==4 and
              totals['rays']==440 and totals['sample_slots']==70400,'Combined diagnostic accounting differs')
    for step in ('15k','300k'):
        a,c=(records[f'g{gate}-{step}'] for gate in (22,24))
        np.testing.assert_array_equal(a['pixels'],c['pixels'])
        case=f['cases'][f'g22-{step}']
        paired[step]={}
        for name,ids in case['cohorts'].items():
            sel=np.isin(a['pixels'],ids)
            keys=('fg_acc','outer_full_mass','inner_numerator','outer_numerator','full_depth','full_normalized_depth',
                  'full_inner_depth','independent_inner_depth','dominant_midpoint','peak_fraction',
                  'midpoint_spread_90','field_sdf')
            paired[step][name]={k:dist((c[k]-a[k])[sel]) for k in keys}
            paired[step][name]['native_normal_change_degrees']=dist(normal_error(
                c['normal_native_display'],a['normal_native_display'])[sel])
    plot_normals(root,records,f)
    b.write(root/'verification.json',dict(protocol=b.PROTOCOL,commit=args.commit,freeze_sha256=args.freeze_sha256,
        authorization_sha256=args.authorization_sha256,foreground_mass_threshold=MASS,opacity_thresholds=GATES,
        scientific_work=totals,cases=tables,matched_gate24_minus_gate22=paired,
        figure=b.item(root/'diagnostic-normals.pdf'),
        artifacts={x.relative_to(root).as_posix():b.item(x) for name in b.CASES for x in (root/name).iterdir() if x.is_file()}))
