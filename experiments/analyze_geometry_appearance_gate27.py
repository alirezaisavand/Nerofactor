"""Saved-data Gate 27 scientific metrics and bounded nuisance profiling."""
import itertools
import json

import numpy as np
import torch

from benchmarks import geometry_appearance_gate27 as g
from benchmarks.beckmann_reflectance_v2 import integrate
from experiments.geometry_appearance_gate26 import derivative, discrepancy
from scientific_variants import geometry_appearance_gate27 as model

EPS = .001
METHODS = (*model.ARMS,'known_quadrature')


def read_arrays(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def loss(residual):
    return np.sqrt((residual**2).sum(-1)+EPS)-np.sqrt(EPS)


def cosine(x,y,minimum):
    a=np.linalg.norm(x,axis=-1);b=np.linalg.norm(y,axis=-1)
    return np.divide((x*y).sum(-1),a*b,out=np.full(a.shape,np.nan),where=(a>=minimum)&(b>=minimum)).clip(-1,1)


def stats(values):
    a=np.asarray(values)
    a=a[np.isfinite(a)]
    if not len(a):
        return dict(count=0)
    return dict(count=len(a),median=float(np.median(a)),p95=float(np.quantile(a,.95)),mean=float(np.mean(a)))


def score_gradients(pred,truth,eligible,h,f):
    target=truth[:,0,None]
    data=pred.reshape(len(pred),len(f['centers_rad']),9,3)
    ref=truth.reshape(data.shape)
    j=derivative(np.moveaxis(data,2,0),h,True)
    rj=derivative(np.moveaxis(ref,2,0),h,True)
    error=(data[:,:,0]-target)
    ref_error=(ref[:,:,0]-target)
    def gradient(jac,res):
        return np.einsum('...ij,...i->...j',jac,res)/np.sqrt((res**2).sum(-1)+EPS)[...,None]
    p,q=gradient(j,error),gradient(rj,ref_error)
    cos=cosine(p,q,f['gradient_min_norm'])
    true=eligible[:,0]
    off=eligible.copy()
    off[:,0]=False
    resolved=off&np.isfinite(cos)
    sv=np.linalg.svd(j[eligible],compute_uv=False)
    rv=np.linalg.svd(rj[eligible],compute_uv=False)
    rel=np.linalg.norm((j-rj)[eligible],axis=(-2,-1))
    norm=np.linalg.norm(rj[eligible],axis=(-2,-1))
    relative=rel[norm>=f['jacobian_min_norm']]/norm[norm>=f['jacobian_min_norm']]
    jcos=cosine(j[eligible].reshape(-1,6),rj[eligible].reshape(-1,6),f['jacobian_min_norm'])
    curvature=(loss(data[:,0,5:7]-target)+loss(data[:,0,7:9]-target)-2*loss(error[:,0])[:,None])/(h/2)**2
    ref_curvature=(loss(ref[:,0,5:7]-target)+loss(ref[:,0,7:9]-target)-2*loss(ref_error[:,0])[:,None])/(h/2)**2
    if true.any():
        rmse=float(np.sqrt(np.mean(error[true,0]**2)))
        # Positive-semidefinite local information component, not the residual Hessian.
        gn=sv**2 / np.sqrt((error[eligible]**2).sum(-1,keepdims=True)+EPS)
    else:
        rmse,gn=None,np.empty((0,2))
    return dict(true_count=int(true.sum()),off_count=int(off.sum()),resolved=int(resolved.sum()),
        undefined_cosines=int((off&~resolved).sum()),wrong_descent=int((resolved&(cos<0)).sum()),
        specular_RGB_RMSE=rmse,true_loss=stats(loss(error[true,0])),
        true_normal_gradient=stats(np.linalg.norm(p[true,0],axis=-1)),
        loss_cosine=stats(cos[resolved]),jacobian_cosine=stats(jcos),jacobian_relative=stats(relative),
        minimum_singular=stats(sv[:,1]),maximum_singular=stats(sv[:,0]),reference_minimum_singular=stats(rv[:,1]),
        smallest_gn_eigenvalue=stats(gn[:,1]),curvature_x=stats(curvature[true,0]),curvature_y=stats(curvature[true,1]),
        reference_curvature_x=stats(ref_curvature[true,0]),reference_curvature_y=stats(ref_curvature[true,1]),
        numerator_unresolved_stencils=int((~eligible).sum()))


def recovery(grid,eligible,axis,starts):
    if not eligible.all():
        return dict(status='undefined_incomplete_common_grid',omitted=int((~eligible).sum()))
    paths=[]
    for seed in starts:
        current=tuple(axis.index(x) for x in seed)
        chain=[current]
        for _ in range(len(axis)**2):
            neighbors=[(current[0]+i,current[1]+j) for i,j in itertools.product((-1,0,1),repeat=2)
                       if 0<=current[0]+i<len(axis) and 0<=current[1]+j<len(axis)]
            nxt=min(neighbors,key=lambda t:(grid[t],t))
            if grid[nxt]>=grid[current]-1e-13:
                break
            current=nxt
            chain.append(nxt)
        coords=[[axis[i],axis[j]] for i,j in chain]
        paths.append(dict(path=coords,angle_deg=float(np.rad2deg(np.linalg.norm(coords[-1]))),
                          loss_initial=float(grid[chain[0]]),loss_final=float(grid[current])))
    return dict(status='defined',paths=paths)


def report(f,reference,predictions,out):
    ref={k:read_arrays(reference/(k+'.npz')) for k in ('fit','held','sweep','landscape')}
    pr={k:read_arrays(predictions/(k+'.npz')) for k in ref}
    held=ref['held']
    eligible=held['eligible']&held['eligible'][:,0:1]
    summary={}
    views=len(f['cases']['landscape_views_deg'])
    axis=f['landscape_axis']; zero=len(axis)//2*len(axis)+len(axis)//2
    h=f['difference_step']
    paths={}
    angular={}
    for l,light in enumerate(f['lights']):
        row={}
        for seed in f['seeds']:
            for arm in (*METHODS,'A-FG','B-FG'):
                if arm=='known_quadrature' and seed!=f['seeds'][0]:
                    continue
                key=f'{light}-{seed}-{arm}'
                def spec(kind):
                    return ref[kind]['known_light_selected_order_specular'][:,:,l] if arm=='known_quadrature' else pr[kind][key]
                truth=held['components'][:,:,l,2]
                pred=held['components'][:,:,l,0]+spec('held')
                values=dict(all=score_gradients(pred,truth,eligible,h,f))
                for label in np.unique(held['cohort']):
                    select=held['cohort']==label
                    values[label]=score_gradients(pred[select],truth[select],eligible[select],h,f)
                if arm!='known_quadrature':
                    a=ref['fit']; fit_mask=a['eligible'][:,0]
                    diff=spec('fit')[:,0]-a['components'][:,0,l,1]
                    values['fit_RGB_RMSE']=float(np.sqrt(np.mean(diff[fit_mask]**2)))
                    values['fit_count']=int(fit_mask.sum())
                y=ref['landscape']['components'][:,:,l,0]+spec('landscape')
                orig=ref['landscape']['components'][:,zero,l,2][:,None]
                costs=loss(y-orig).reshape(-1,views,len(axis),len(axis))
                keep=ref['landscape']['eligible'].reshape(costs.shape)
                paths[key]=[]
                for index,(cost,valid) in enumerate(zip(costs,keep)):
                    paths[key].append(dict(field=index,single=recovery(cost[0],valid[0],axis,f['recovery_starts']),
                                          multi=recovery(cost.mean(0),valid.all(0),axis,f['recovery_starts'])))
                mask=ref['sweep']['eligible'][:,0]
                angular[key]=[x.tolist() if passed else None for passed,x in zip(mask,spec('sweep')[:,0])]
                row[key]=values
        summary[light]=row
    angular['reference']={light:[x.tolist() if passed else None for x,passed in zip(
        ref['sweep']['components'][:,0,l,1],ref['sweep']['eligible'][:,0])]
        for l,light in enumerate(f['lights'])}
    witness=json.loads((predictions/'live-gradient-witness.json').read_text())
    i=witness['row'];start=witness['stencil_center']*9
    audit={}
    for key,jac in witness['values'].items():
        fd=derivative(pr['held'][key][i,start:start+9],h,True)
        audit[key]=dict(max_absolute=float(np.max(abs(fd-np.array(jac)))),
                        normalized_difference=discrepancy(np.array(jac),fd,*f['learned_gradient_witness_tolerance']))
    result=dict(eligible={k:int(v['eligible'].sum()) for k,v in ref.items()},
        common_held_stencils=int(eligible.sum()),common_held_true=int(eligible[:,0].sum()),
        gradient_witness=audit,metrics=summary,recovery=paths,angular=angular)
    g.write(out/'metrics.json',result)
    plot(out,f,result,ref,pr)
    return result


def profile_gain(spec,diffuse,target,bound):
    """Exact convex scalar gain minimization up to 32 fixed bisection steps."""
    lo,hi=np.exp(np.asarray(bound))
    for _ in range(32):
        mid=(lo+hi)/2
        residual=diffuse+mid*spec-target
        d=float(np.sum((spec*residual).sum(-1)/np.sqrt((residual**2).sum(-1)+EPS)))
        if d<0:
            lo=mid
        else:
            hi=mid
    gain=(lo+hi)/2
    return float(np.mean(loss(diffuse+gain*spec-target))),float(gain)


def projected_information(normal_j, nuisance_j):
    u,s,_=np.linalg.svd(nuisance_j,full_matrices=False)
    keep=s>=max(1e-8,1e-5*(s[0] if len(s) else 0.))
    u=u[:,keep]
    projected=normal_j-u@(u.T@normal_j)
    return dict(nuisance_rank=int(keep.sum()),nuisance_singular=s.tolist(),
                normal_singular=np.linalg.svd(normal_j,compute_uv=False).tolist(),
                projected_normal_singular=np.linalg.svd(projected,compute_uv=False).tolist())


def nuisance(f,order,reference,out,networks,result,budget):
    spec=f['nuisance']; light=spec['light']
    l=list(f['lights']).index(light)
    held=read_arrays(reference/'held.npz')
    package=read_arrays(out/'predictions'/'held.npz')
    n=len(held['fields'])
    if result['common_held_true']/n<spec['minimum_true_fraction']:
        g.write(out/'nuisance.json',dict(status='skipped_insufficient_common_reference'))
        return
    h=f['difference_step']
    rgb=np.array(f['color'])
    f0=torch.tensor(.04*(1-f['metallic'])+f['metallic']*rgb)
    values=[]
    for ids,seed,arm in itertools.product(spec['held_multiview_rows'],f['seeds'],spec['arms']):
        ids=np.array(ids)
        net=networks[light,seed,arm]
        target=held['components'][ids,0,l,2]
        widths=held['fields'][ids,6:]
        for center in spec['centers']:
            if not held['eligible'][ids][:,[0,center]].all():
                values.append(dict(ids=ids.tolist(),seed=seed,arm=arm,center=center,status='undefined_reference'))
                continue
            j=center*9
            diffuse=held['components'][ids,j:j+9,l,0]
            base=package[f'{light}-{seed}-{arm}'][ids,j:j+9]
            offsets=np.tile(held['offsets'][j:j+9],(len(ids),1))
            rows=np.repeat(held['fields'][ids],9,axis=0)
            predictions={0.:base}
            failed_scale=[]
            scales=sorted({*spec['log_width_grid'],-spec['log_width_difference'],spec['log_width_difference']}-{0.})
            for logscale in scales:
                varied=rows.copy()
                varied[:,6:]*=np.exp(logscale)
                fields=torch.from_numpy(varied);u=torch.from_numpy(offsets)
                frame,wo=model.frame_and_view(fields,u)
                if arm!='D':
                    local=(wo[:,None,:]@frame).squeeze(1).numpy()
                    candidates=[]
                    for k in f['reference_orders'][:2]:
                        budget.charge('reference_directions',len(fields)*4*k*k)
                        candidates.append(integrate(local,varied[:,6:],np.broadcast_to(rgb,(len(fields),3)),
                            np.full(len(fields),f['metallic']),k)['specular'])
                    if discrepancy(candidates[1],candidates[0],*f['convergence']['radiance'])>1:
                        failed_scale.append(logscale)
                    energy=torch.from_numpy(candidates[-1].astype(np.float32))
                else:
                    energy=torch.ones(len(fields),3)
                with torch.no_grad():
                    batches=[]
                    for start in range(0,len(fields),16):
                        end=min(len(fields),start+16)
                        budget.charge('eval_decoder_points',(end-start)*(4*order**2 if arm=='D' else 1))
                        budget.charge('geometry_direction_slots',(end-start)*4*order**2 if arm=='D' else 0)
                        batches.append(model.predict(net,arm,fields[start:end],u[start:end],energy[start:end],f0,order).numpy())
                predictions[logscale]=np.concatenate(batches).reshape(len(ids),9,3)
            if failed_scale:
                values.append(dict(ids=ids.tolist(),seed=seed,arm=arm,center=center,status='undefined_energy',
                                   failed_scales=failed_scale))
                continue
            prof=[]
            for off in range(9):
                options=[]
                for scale in spec['log_width_grid']:
                    value,gain=profile_gain(predictions[scale][:,off],diffuse[:,off],target,spec['log_gain_bounds'])
                    options.append((value,scale,gain))
                prof.append(min(options))
            frozen=loss(diffuse+base-target[:,None]).mean(0)
            p=np.asarray(prof)
            hscale=spec['log_width_difference']
            jnorm=derivative(np.moveaxis(base+diffuse,1,0),h,True).reshape(-1,2)
            jrough=(predictions[hscale][:,0]-predictions[-hscale][:,0]).ravel()/(2*hscale)
            jgain=base[:,0].ravel()
            switches=(p[5:7,1]!=p[7:9,1])|(p[5:7,1]!=p[0,1])
            profile_gradient=derivative(p[:,0],h,True)
            step_sensitive=discrepancy(profile_gradient,derivative(p[:,0],h,False),
                                      *spec['profile_gradient_tolerance'])>1
            values.append(dict(ids=ids.tolist(),seed=seed,arm=arm,center=center,status='defined',
                        frozen_loss=frozen.tolist(),profiled=p.tolist(),frozen_gradient=derivative(frozen,h,True).tolist(),
                        profiled_gradient=None if switches.any() or step_sensitive else profile_gradient.tolist(),
                        active_width_switches=switches.tolist(),step_sensitive=bool(step_sensitive),
                        information=projected_information(jnorm,np.column_stack((jgain,jrough)))))
    g.write(out/'nuisance.json',dict(status='complete',light=light,records=values))


def plot(out,f,result,ref,pr):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
    az=np.arange(0,360,15)
    fig,axes=plt.subplots(1,3,figsize=(9,3),constrained_layout=True)
    for ax,light in zip(axes,f['lights']):
        for arm in (*model.ARMS,'reference'):
            rows=result['angular']['reference'][light] if arm=='reference' else result['angular'][f'{light}-{f["seeds"][0]}-{arm}']
            rgb=np.array([v if v is not None else [np.nan]*3 for v in rows])
            ax.plot(az,rgb@np.array([.2126,.7152,.0722]),label=arm,ls='--' if arm=='reference' else '-')
        ax.set(title=light,xlabel='Azimuth (°)',ylabel='Specular luminance')
    axes[-1].legend(frameon=False)
    fig.savefig(out/'azimuth.pdf');plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(8.6,3),constrained_layout=True)
    for ax,light in zip(axes,f['lights']):
        for deviation,seed in zip((-.13,.13),f['seeds']):
            yy=[]
            for arm in model.ARMS:
                row=result['metrics'][light][f'{light}-{seed}-{arm}']['all']
                yy.append(row['wrong_descent']/row['resolved'] if row['resolved'] else np.nan)
            ax.scatter(np.arange(4)+deviation,yy,label=str(seed))
        ax.set(title=light,xticks=np.arange(4),xticklabels=model.ARMS,ylim=(-.03,1.03),ylabel='Wrong descent fraction')
    axes[-1].legend(frameon=False)
    fig.savefig(out/'gradient-alignment.pdf');plt.close(fig)

    ref_grid=ref['landscape']
    q=ref_grid['components']
    values=pr['landscape']
    n=len(f['landscape_axis']); views=len(f['cases']['landscape_views_deg'])
    zero=n//2*n+n//2
    light='L2'; l=list(f['lights']).index(light)
    truth=q[-views:,zero,l,2][:,None]
    panels={}
    for arm in ('A','B','C','D','reference'):
        y=q[-views:,:,l,2] if arm=='reference' else values[f'{light}-{f["seeds"][0]}-{arm}'][-views:]+q[-views:,:,l,0]
        z=loss(y-truth)
        z=np.where(ref_grid['eligible'][-views:],z,np.nan)
        panels[arm]=z.mean(0).reshape(n,n)
    fig,axes=plt.subplots(1,5,figsize=(9,2.7),constrained_layout=True)
    from matplotlib.colors import LogNorm
    norm=LogNorm(vmin=1e-8,vmax=max(1e-7,max(float(np.nanmax(z)) for z in panels.values())))
    for ax,(arm,z) in zip(axes,panels.items()):
        image=ax.imshow(z.T.clip(1e-8),origin='lower',extent=(-.14,.14,-.14,.14),norm=norm,cmap='viridis')
        ax.plot(0,0,'w+');ax.set(title=arm,xlabel='Normal x (rad)',xticks=[-.12,0,.12],yticks=[-.12,0,.12])
    axes[0].set_ylabel('Normal y (rad)')
    fig.colorbar(image,ax=axes,shrink=.7,label='L2 multiview loss')
    fig.savefig(out/'local-landscape.pdf');plt.close(fig)
