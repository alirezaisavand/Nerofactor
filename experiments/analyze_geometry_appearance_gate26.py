"""File-only Gate 26 metrics, matched recovery paths and scientific figures."""
import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.geometry_appearance_gate26 import METHODS, COMPONENTS
from experiments.geometry_appearance_gate26 import derivative, item
from infrastructure.signatures import require

EPSILON = .001


def stats(values):
    x=np.asarray(values)
    if not x.size:
        return dict(count=0,median=None,p95=None,mean=None)
    return dict(count=len(x),median=float(np.median(x)),p95=float(np.quantile(x,.95)),mean=float(x.mean()))


def loss(rgb,target):
    return np.sqrt(((rgb-target)**2).sum(axis=-1)+EPSILON)-np.sqrt(EPSILON)


def collect_gradients(rows,plan):
    h=plan['difference_step_radians']
    lights=list(plan['lights'])
    p=plan['gradient_min_norm']
    by_key={(r['material'],r['elevation'],r['azimuth'],r['center']):r for r in rows}
    metrics=defaultdict(list)
    samples=[]
    for (material,el,az,center),r in by_key.items():
        base=by_key.get((material,el,az,0))
        if not r['convergence']['passed'] or base is None or not base['convergence']['passed']:
            continue
        target=np.array(base['value'])[0,-1,:,-1]
        value=np.array(r['value'])
        rgb=value[0]
        jac=derivative(value,h,True)[:,:,-1]
        residual=rgb[:,:,-1]-target
        gradient=np.einsum('mlrc,mlr->mlc',jac,residual)/np.sqrt((residual**2).sum(-1)+EPSILON)[...,None]
        for i,arm in enumerate(METHODS):
            for j,light in enumerate(lights):
                singular=np.linalg.svd(jac[i,j],compute_uv=False)
                gnorm,refnorm=np.linalg.norm(gradient[[i,-1],j],axis=1)
                cosine=None
                if min(gnorm,refnorm)>=p:
                    cosine=float(np.clip(gradient[i,j]@gradient[-1,j]/(gnorm*refnorm),-1,1))
                ref_jac=jac[-1,j]
                jnorm=np.linalg.norm(ref_jac)
                local_jac_norm=np.linalg.norm(jac[i,j])
                jcos=None
                if min(jnorm,local_jac_norm)>=plan['jacobian_min_norm']:
                    jcos=float(np.clip((jac[i,j]*ref_jac).sum()/(jnorm*local_jac_norm),-1,1))
                error=np.square(rgb[i,j]-rgb[-1,j]).mean(axis=-1)
                row=dict(material=material,elevation=el,azimuth=az,center=center,light=light,method=arm,
                    diffuse_squared_error=float(error[0]),specular_squared_error=float(error[1]),
                    total_squared_error=float(error[2]),bias_loss=float(loss(rgb[i,j,-1],target[j])),
                    gradient_norm=float(gnorm),ref_gradient_norm=float(refnorm),cosine=cosine,
                    negative_specular_channels=int((rgb[i,j,1]<0).sum()),
                    wrong_descent=None if cosine is None else bool(cosine<0),jacobian_cosine=jcos,
                    jacobian_relative_error=float(np.linalg.norm(jac[i,j]-ref_jac)/jnorm) if jnorm>=plan['jacobian_min_norm'] else None,
                    smallest_singular=float(singular[1]),largest_singular=float(singular[0]),
                    singular_ratio=float(singular[1]/singular[0]) if singular[0]>=plan['jacobian_min_norm'] else None)
                metrics[(light,arm)].append(row)
                samples.append(row)

    def summarize(items):
        at=[x for x in items if x['center']==0]
        away=[x for x in items if x['center']!=0]
        cos=[x['cosine'] for x in away if x['cosine'] is not None]
        result=dict(at_truth_count=len(at),off_truth_count=len(away),undefined_loss_cosines=len(away)-len(cos),
                    negative_specular_channels=sum(x['negative_specular_channels'] for x in items),
                    wrong_descent=sum(x<0 for x in cos),wrong_descent_fraction=sum(x<0 for x in cos)/len(cos) if cos else None,
                    gradient_cosine=stats(cos),true_normal_gradient_norm=stats([x['gradient_norm'] for x in at]),
                    true_normal_loss=stats([x['bias_loss'] for x in at]))
        for k in ('jacobian_relative_error','jacobian_cosine','smallest_singular','largest_singular','singular_ratio'):
            result[k]=stats([x[k] for x in items if x[k] is not None])
        for k in COMPONENTS:
            result[k+'_RMSE']=float(np.sqrt(np.mean([x[k+'_squared_error'] for x in at]))) if at else None
        return result

    groups={}
    for (light,arm), values in metrics.items():
        row=dict(all=summarize(values))
        for field,levels in [('material',[v['name'] for v in plan['materials']]),
                             ('elevation',plan['view_elevations_deg'])]:
            row[field]={k:summarize([x for x in values if x[field]==k]) for k in levels}
        groups.setdefault(light,{})[arm]=row
    return groups,samples


def recover(rows,plan):
    axis=plan['landscape']['axis_radians']
    xy=list(itertools.product(axis,repeat=2))
    arrays=defaultdict(dict)
    for row in rows:
        arrays[row['material']][(row['elevation'],row['azimuth'],tuple(row['offset']))]=row
    routes=[]
    maps={}
    for material,lookup in arrays.items():
        single=tuple(plan['landscape']['views_deg'][0])
        multiview=[tuple(v) for v in plan['landscape']['views_deg']]
        for scope,views in (('single',[single]),('multi',multiview)):
            needed=[lookup[(*w,z)] for w,z in itertools.product(views,xy)]
            if not all(row['convergence']['passed'] for row in needed):
                routes.append(dict(material=material,scope=scope,status='undefined_incomplete_grid',
                                   missing_cells=sum(not row['convergence']['passed'] for row in needed)))
                continue
            rgb=np.array([r['value'] for r in needed])[:,:,:,-1].reshape(len(views),len(axis),len(axis),len(METHODS),2,3)
            zero=axis.index(0.)
            targets=rgb[:,zero,zero,-1][:,None,None,None]
            grid=loss(rgb,targets).mean(axis=0)
            maps[material,scope]=grid
            for i,method in enumerate(METHODS):
                for j,light in enumerate(plan['lights']):
                    values=grid[:,:,i,j]
                    for pair in plan['landscape']['starts_radians']:
                        current=tuple(axis.index(t) for t in pair)
                        path=[current]
                        for _ in range(len(xy)):
                            neighbors=[(current[0]+dx,current[1]+dy) for dx,dy in itertools.product((-1,0,1),repeat=2)
                                       if 0<=current[0]+dx<len(axis) and 0<=current[1]+dy<len(axis)]
                            nxt=min(neighbors,key=lambda k:(values[k],k))
                            if values[nxt]>=values[current]-1e-13:
                                break
                            path.append(nxt)
                            current=nxt
                        offsets=[[axis[x],axis[y]] for x,y in path]
                        routes.append(dict(material=material,scope=scope,method=method,light=light,status='defined',
                            path_radians=offsets,final_angle_deg=float(np.degrees(np.linalg.norm(offsets[-1]))),
                            initial_loss=float(values[path[0]]),final_loss=float(values[current])))
    return routes,maps


def figures(rows,groups,maps,routes,plan,dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    plt.rcParams.update({'pdf.fonttype':42,'font.size':9})
    show=('A','B','C','D','E','F','reference')
    colors=dict(zip(show,('#545454','#aa6126','#198277','#9a6aa3','#6d9835','#136caa','#151515')))
    az=sorted(rows,key=lambda x:x['azimuth'])
    fig,axis=plt.subplots(1,2,figsize=(8.2,3.4),layout='constrained')
    for j,(light,ax) in enumerate(zip(plan['lights'],axis)):
        x=np.array([r['azimuth'] for r in az])
        for method in show:
            rgb=np.array([r['value'][METHODS.index(method)][j][1] if r['convergence']['passed'] else [np.nan]*3 for r in az])
            ax.plot(x,rgb@np.array([.2126,.7152,.0722]),label=method,color=colors[method],
                    ls='--' if method in ('A','B','reference') else '-',lw=1.1)
        ax.set(xlabel='View azimuth (°)',ylabel='Linear specular luminance',title=light,xticks=[0,90,180,270,345])
        ax.grid(alpha=.18)
    axis[-1].legend(fontsize=7,frameon=False,ncol=2)
    fig.savefig(dest/'angular-response.pdf')
    plt.close(fig)

    fig,axis=plt.subplots(1,2,figsize=(8.2,3.6),layout='constrained')
    for light,ax in zip(plan['lights'],axis):
        entries=[groups[light][k]['all'] for k in show]
        err=[x['gradient_cosine']['median'] for x in entries]
        wrong=[x['wrong_descent_fraction'] for x in entries]
        x=np.arange(len(show))
        ax.plot(x,err,'o-',label='Median alignment',color='#187690')
        ax.plot(x,wrong,'s--',label='Incorrect descent fraction',color='#aa472c')
        ax.set(xticks=x,xticklabels=show,ylim=(-1.05,1.05),title=light)
        ax.grid(alpha=.2)
    axis[1].legend(frameon=False,fontsize=8,loc='lower right')
    fig.savefig(dest/'gradient-alignment.pdf')
    plt.close(fig)

    material=plan['landscape']['figure_material']
    keys=[(material,s) for s in ('single','multi') if (material,s) in maps]
    if not keys:
        return
    panels=('A','B','E','F','reference')
    fig,axis=plt.subplots(len(keys),len(panels),squeeze=False,figsize=(9.2,2.4*len(keys)),layout='constrained')
    limit=max(float(maps[key][:,:,:,1].max()) for key in keys)
    vertices=plan['landscape']['axis_radians']
    dx=(vertices[1]-vertices[0])/2
    bound=[vertices[0]-dx,vertices[-1]+dx]*2
    for axis_row,key in zip(axis,keys):
        for ax,method in zip(axis_row,panels):
            k=METHODS.index(method)
            z=maps[key][:,:,k,1]
            image=ax.imshow(z.T.clip(1e-8),origin='lower',extent=bound,norm=LogNorm(1e-8,max(limit,1e-7)),cmap='viridis')
            ax.plot(0,0,'+',color='white',ms=8)
            for row in routes:
                if (row['material'],row['scope'],row.get('light'),row.get('method'))==(*key,'L1',method):
                    path=np.array(row['path_radians'])
                    ax.plot(*path.T,color='#f7bc63',lw=.8,marker='.',ms=2)
            ax.set(title=f'{key[1]} · {method}',xlabel='Normal x (rad)',xticks=[-.12,0,.12],yticks=[-.12,0,.12])
        axis_row[0].set_ylabel('Normal y (rad)')
    fig.colorbar(image,ax=axis,shrink=.75,label='Floor-subtracted linear RGB loss')
    fig.savefig(dest/'local-loss-landscapes.pdf')
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('capture',type=Path)
    ap.add_argument('destination',type=Path)
    args=ap.parse_args()
    plan=json.loads((args.capture/'plan.json').read_text())
    receipt=json.loads((args.capture/'receipt.json').read_text())
    source=args.capture/'cases.jsonl'
    require(item(source)==receipt['case_sha256'] and item(args.capture/'plan.json')==receipt['plan_sha256'],
            'Detached Gate 26 capture or plan')
    require(receipt['total_slots']==sum(receipt['slots_by_route'].values())<=plan['slots'],'Unbounded result')
    rows=defaultdict(list)
    for line in source.read_text().splitlines():
        row=json.loads(line)
        rows[row['phase']].append(row)
    groups,gradients=collect_gradients(rows['gradient'],plan)
    recovery,maps=recover(rows['landscape'],plan) if receipt['status']=='complete' else ([],{})
    counts={}
    for phase,records in rows.items():
        if phase=='incident_check':
            continue
        counts[phase]=dict(rows=len(records),passed=sum(x['convergence']['passed'] for x in records),
                           final_orders=dict(Counter(x['convergence']['tried'][-1]['fine'] for x in records)),
                           nonconverged=[{k:v for k,v in r.items() if k!='value'} for r in records if not r['convergence']['passed']])
    advances={}
    for light,arms in groups.items():
        advances[light]={}
        for previous,candidate in (('A','B'),('B','C'),('C','D'),('D','E_iso'),('E_iso','E'),('A','F')):
            a,b=(arms[k]['all'] for k in (previous,candidate))
            advances[light][candidate]={k:b[k]-a[k] if a[k] is not None and b[k] is not None else None
                                        for k in ('specular_RMSE','total_RMSE','wrong_descent_fraction')}
    dest=args.destination
    dest.mkdir(parents=True)
    results=dict(convergence=counts,groups=groups,stage_deltas=advances,recovery=recovery,
                 incident_witnesses=rows['incident_check'],receipt=receipt)
    (dest/'summary.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    with (dest/'gradient-metrics.jsonl').open('x') as stream:
        for row in gradients:
            stream.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
    if receipt['status']=='complete':
        figures(rows['azimuth'],groups,maps,recovery,plan,dest)


if __name__=='__main__':
    main()
