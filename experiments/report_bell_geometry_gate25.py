"""File-only paired factorial analysis on calibrated raster and physical supports."""
from collections import defaultdict
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from benchmarks import bell_geometry_gate25 as b
from experiments.analyze_bell_practical_joint_gate23 import pool_scores, residual_sums
from experiments.evaluate_bell_tensor_appearance_gate24 import deviations, distribution, numeric
from experiments.render_bell_practical_joint_gate23 import merge


def contrasts(values):
    """Positive values are worse for each error, with tensor-by-mask-removal interaction."""
    a,b0,c,d = (values[k] for k in b.CELLS)
    if any(x is None for x in (a,b0,c,d)):
        return None
    with_mask, without_mask = b0-a,d-c
    remove_original, remove_tensor = c-a,d-b0
    return dict(tensor_with_mask=with_mask,tensor_without_mask=without_mask,
                remove_mask_original=remove_original,remove_mask_tensor=remove_tensor,
                tensor_main=(with_mask+without_mask)/2,mask_removal_main=(remove_original+remove_tensor)/2,
                interaction=without_mask-with_mask)


def scenes(f, root):
    return {k:Path(f['archives'][k][0]) if k in f['archives'] else root/k for k in b.CELLS}


def raster(f, directory, step, camera):
    folder=directory/'evaluate'/str(step)
    if (folder/'rasters'/f'{camera}.npz').is_file():
        return numeric(folder/'rasters'/f'{camera}.npz')
    archived=numeric(Path(f['acquisition'])/'geometry/rays'/f'{camera}.npz')
    # A verified absent supported mesh predicts background on the entire camera.
    hit=archived['hit']
    return dict(oracle_hit=hit,common=np.zeros_like(hit),valid=np.zeros_like(hit),
                reconstructed_hit=np.zeros_like(hit),directions=archived['directions'],
                reconstructed_normal=np.zeros_like(archived['normals']),oracle_normal=archived['normals'],
                reconstructed_depth=np.zeros_like(archived['depth']),oracle_depth=archived['depth'],
                reconstructed_position=np.zeros_like(archived['positions']),oracle_position=archived['positions'])


def held_render(f, cell, directory, camera, ids):
    if cell=='Gate22':
        h=f['historical_rgb'][camera]; past=Path(f['gate23_held'])
        p=numeric(b.check(past/f'camera-{camera}.npz',h['prediction']))
        m=numeric(b.check(past/f'camera-{camera}-support.npz',h['support']))
        np.testing.assert_array_equal(p['pixels'],m['pixels'])
        np.testing.assert_array_equal(ids,p['pixels'][m['true_defined']])
        return p['components'][:,m['true_defined'],3]
    if len(ids)==0:
        return np.empty((2,0,3,3))
    p=numeric(directory/'evaluate/300000/fixed-material'/f'{camera}.npz')
    np.testing.assert_array_equal(p['pixels'],ids)
    return p['components'][:,:,0]


def supports(cells, key):
    result={cell:(cell,) for cell in cells}
    result.update({'+'.join(pair):pair for pair in combinations(cells,2)})
    result['all_four']=tuple(cells)
    return {name:(group,np.logical_and.reduce([cells[cell][key] for cell in group])) for name,group in result.items()}


def support_counts(data):
    oracle,hit,valid=(data[k] for k in ('oracle_hit','reconstructed_hit','valid'))
    return dict(raster=len(oracle), oracle=int(oracle.sum()),hits=int(hit.sum()),
                missing=int((oracle&~hit).sum()),excess=int((hit&~oracle).sum()),
                invalid=int((oracle&hit&~valid).sum()),valid=int(valid.sum()))


def score_rows(geometry, squared, support):
    errors={k:distribution(np.concatenate(values)) for k,values in geometry.items()}
    for field, threshold in (('normal_degrees',30),('displacement',.02)):
        errors[field]['severe']=sum(int((x>threshold).sum()) for x in geometry[field])
    rgb={k:pool_scores(v) for k,v in squared.items()}
    return dict(errors=errors,rendering=rgb,support=support)


def errors_for_factorial(scored, full):
    values={}
    for name,entry in scored.items():
        for k in ('normal_degrees','absolute_depth','displacement'):
            for stat in ('median','p95','p99','severe'):
                if stat=='severe' and (k=='absolute_depth' or not entry['errors'][k]['count']):
                    continue
                values.setdefault(f'{k}_{stat}',{})[name]=entry['errors'][k].get(stat)
        for k,v in entry['rendering'].items():
            if not k.endswith('coarse_fine'):
                values.setdefault(f'{k}_RMSE',{})[name]=v['RMSE']
        r=full[name]; intersection=r['oracle']-r['missing']
        for k,value in [('silhouette_error',1-intersection/(r['oracle']+r['excess'])),
                        ('correspondence_failure',1-r['valid']/r['oracle']),
                        ('missing',r['missing']),('excess',r['excess']),('invalid',r['invalid']),
                        ('support_failures',r['missing']+r['excess']+r['invalid'])]:
            values.setdefault(k,{})[name]=value
    return {k:contrasts({name:vals.get(name) for name in b.CELLS}) for k,vals in values.items()}


def comparison(f, directories):
    groups=defaultdict(lambda:defaultdict(list))
    squared=defaultdict(lambda:defaultdict(list))
    full=defaultdict(lambda:defaultdict(int))
    cameras={}
    for c in f['splits']['held_view_nvs']:
        data={cell:raster(f,d,300000,c) for cell,d in directories.items()}
        rgb={cell:held_render(f,cell,d,c,np.flatnonzero(data[cell]['valid']))
             for cell,d in directories.items()}
        base=data['Gate22']
        for raster_data in data.values():
            np.testing.assert_array_equal(base['oracle_hit'],raster_data['oracle_hit'])
            np.testing.assert_array_equal(base['directions'],raster_data['directions'])
        old=numeric(b.check(Path(f['reference_root'])/f'camera-{c}.npz',f['inventory'][c]['reference']))
        name=f'acquisition/patches/{c}.npz'
        patch=numeric(b.check(Path(f['gate22_root'])/name,f['baseline_files'][name]))
        truth=merge(old,patch,np.flatnonzero(base['oracle_hit']))
        by_camera={}
        valid_scopes=supports(data,'valid')
        for scope,(subset,with_hits) in supports(data,'common').items():
            matched=valid_scopes[scope][1]
            for cell in subset:
                key=scope,cell
                stats=deviations(data[cell],with_hits)
                ir=np.searchsorted(np.flatnonzero(data[cell]['valid']),np.flatnonzero(matched))
                it=np.searchsorted(truth['pixels'],np.flatnonzero(matched))
                target=truth['components'][:,it,0]
                pred=rgb[cell][:,ir]
                res=pred-target
                parts={}
                for j,component in enumerate(('diffuse','specular','RGB')):
                    parts[component]=[residual_sums(pred[1,:,j],target[1,:,j])]
                    parts[component+'_coarse_fine']=[residual_sums(res[0,:,j],res[1,:,j])]
                by_camera.setdefault(scope,{})[cell]=score_rows({k:[v] for k,v in stats.items()},parts,
                    dict(common_hits=int(with_hits.sum()),valid_render=int(matched.sum())))
                for k,v in stats.items():groups[key][k].append(v)
                for k,v in parts.items():squared[key][k].extend(v)
        counts={cell:support_counts(x) for cell,x in data.items()}
        for cell,v in counts.items():
            for k,n in v.items():full[cell][k]+=n
        cameras[c]=dict(full_support=counts,scores=by_camera,
                        factorial=errors_for_factorial(by_camera['all_four'],counts))
    total={}
    for (scope,cell),item in groups.items():
        total.setdefault(scope,{})[cell]=score_rows(item,squared[scope,cell],
             dict(common_hits=sum(len(x) for x in item['normal_degrees']),
                  valid_render=sum(x['points'] for x in squared[scope,cell]['RGB'])))
    threshold=f['quality']['min_oracle_correspondence']
    admissible=all(v['scores']['all_four']['Gate22']['support']['valid_render']/
                   v['full_support']['Gate22']['oracle']>=threshold for v in cameras.values())
    return dict(full_support=full,scores=total,cameras=cameras,
                all_four_render_interpretation='comparative' if admissible else 'limited_overlap_descriptive_only',
                factorial=errors_for_factorial(total['all_four'],full))


def absence_rows(f):
    from benchmarks.bell_geometry_gate10_v1 import paired_surface
    rows=[]
    for split in ('train','validation','held_view_nvs'):
        for c in f['splits'][split]:
            z=numeric(Path(f['acquisition'])/'geometry/rays'/f'{c}.npz')
            oracle=dict(hit=z['hit'],normal=z['normals'],position=z['positions'],depth=z['depth'])
            absent={k:np.zeros_like(v) for k,v in oracle.items()}
            row,_=paired_surface(oracle,absent,z['directions'])
            rows.append(dict(camera=c,split='fitting' if split=='train' else split,**row))
    return rows


def evolution(f, receipts, output):
    pooled={}; records=[]
    for cell,r in receipts.items():
        pooled[cell]={}
        for step in r['steps']:
            rows=absence_rows(f) if step.get('no_supported_surface') else step['fitting']+step['views']
            b.require(len(rows)==128,'Checkpoint camera coverage differs')
            topology=step['topology_after']
            splits={}
            for role in ('fitting','validation','held_view_nvs'):
                group=[v for v in rows if v['split']==role]
                keys=('oracle','common','oracle_only','reconstruction_only','matched_support','excluded_common')
                s={k:sum(v[k] for v in group) for k in keys}
                splits[role]=dict(**s,iou=s['common']/(s['oracle']+s['reconstruction_only']),
                                  valid_fraction=s['matched_support']/s['oracle'])
            pooled[cell][step['step']]=dict(splits=splits,topology=topology,SDF=step['SDF_gate'],
                surface_available=not step.get('no_supported_surface',False),
                geometry_quality_eligible=step['SDF_gate']['passed'] and all(v['passed'] for v in step['views']))
            for v in rows:
                records.append(dict(arm=cell,step=step['step'],camera=v['camera'],split=v['split'],
                    IoU=v['silhouette_iou'],oracle=v['oracle'],common=v['common'],missing=v['oracle_only'],
                    excess=v['reconstruction_only'],invalid=v['excluded_common'],valid=v['matched_support'],
                    normal_p95=(v['signed_normal_error_degrees'] or {}).get('p95'),
                    depth_p95=(v['absolute_depth_error'] or {}).get('p95'),
                    displacement_p95=(v['surface_displacement'] or {}).get('p95'),passes=v['passed']))
    with (output/'per-camera.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(records)
    return pooled


def split_factorial(evolution_rows):
    result={}
    for step in evolution_rows['Gate22']:
        result[step]={}
        for split in evolution_rows['Gate22'][step]['splits']:
            r={cell:evolution_rows[cell][step]['splits'][split] for cell in b.CELLS}
            result[step][split]={name:contrasts({cell:fn(v) for cell,v in r.items()}) for name,fn in (
                ('silhouette_error',lambda v:1-v['iou']),
                ('correspondence_failure',lambda v:1-v['valid_fraction']),
                ('raster_support_failures',lambda v:v['oracle_only']+v['reconstruction_only']+v['excluded_common']))}
    return result


def logged_metric(path, key, cadence):
    for i,line in enumerate(path.read_text().splitlines(),1):
        tokens=line.split()[1:]
        values=dict(zip(tokens[::2],tokens[1::2]))
        yield i*cadence,float(values[key])


def trajectories(directories, output):
    result={}
    for cell,dirpath in directories.items():
        training=b.read(dirpath/'train/training.json')
        train=list(logged_metric(dirpath/'train/logs/train.txt','loss_rgb',20))
        val=list(logged_metric(dirpath/'train/logs/val.txt','val-psnr',1000))
        b.require(len(train)==15000 and len(val)==300 and np.isfinite(train).all() and np.isfinite(val).all(),
                  'Unexpected photometric logging cadence')
        steps,loss=np.asarray(train).T
        # Effective original Bell schedule over zero-based training steps.
        s=steps-1
        weight=np.where(s<=10000,3-2*np.cos(np.pi*s/5000),1.)
        result[cell]=dict(steps=steps.tolist(),weighted_loss=np.asarray(loss).tolist(),
                         excess_rgb=(loss-weight*np.sqrt(.001)).tolist(),
                         validation=val,probes=training['training_witnesses'],
                         train_seconds=training['wall_seconds'],
                         peak_RSS_bytes=training['peak_RSS_bytes'],peak_cuda_bytes=training['peak_cuda_allocated_bytes'])
    b.write(output/'photometric-trajectories.json',result)
    return result


def incident(f, directories, receipts):
    rows={}
    for c, panel in f['incident_pixel_ids'].items():
        captures={}
        for cell,directory in directories.items():
            path=directory/'evaluate/300000'/f'incident-{c}.npz'
            if path.is_file():
                z=numeric(path)
                b.require(np.isin(z['ids'],panel).all(), 'Incident sample outside frozen panel')
                captures[cell]=z
            else:
                b.require(receipts[cell]['incident_visibility'][c]['points']==0,'Absent incident samples')
                captures[cell]=dict(ids=np.empty(0,int),facing=np.zeros((2,0,128),bool),
                                    visible=np.zeros((2,0,128),bool))
        canonical=captures['Gate22']['directions']
        for z in captures.values():
            if 'directions' in z:
                np.testing.assert_array_equal(canonical,z['directions'])
        by_support={}
        all_groups=[(cell,) for cell in b.CELLS]+list(combinations(b.CELLS,2))+[b.CELLS]
        for group in all_groups:
            ids=np.asarray(panel)
            for cell in group:ids=np.intersect1d(ids,captures[cell]['ids'],assume_unique=True)
            cropped={cell:{k:captures[cell][k][:,np.searchsorted(captures[cell]['ids'],ids)]
                            for k in ('facing','visible')} for cell in group}
            shared=np.logical_and.reduce([z['facing'].all(axis=0) for z in cropped.values()])
            origin=cropped[group[0]]
            for z in cropped.values():
                np.testing.assert_array_equal(z['visible'][0],origin['visible'][0])
                np.testing.assert_array_equal(z['facing'][0],origin['facing'][0])
            scopes={}
            for cell,z in cropped.items():
                scopes[cell]=dict(horizon=int(np.count_nonzero(z['facing'][0]^z['facing'][1])),
                     visibility=int(np.count_nonzero((z['visible'][0]^z['visible'][1])&shared)))
            by_support['+'.join(group)]=dict(panel_points=len(panel),retained=len(ids),direction_pairs=len(ids)*128,
                                            jointly_above=int(shared.sum()),errors=scopes)
        rows[c]=by_support
    return rows


def figures(f, directories, output, result, photo):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
    fig,axes=plt.subplots(2,2,figsize=(9,6),constrained_layout=True)
    for cell,r in photo.items():
        axes[0,0].plot(r['steps'],r['excess_rgb'],lw=.5,label=cell)
        x,y=np.array(r['validation']).T
        axes[0,1].plot(x,y,lw=.8,label=cell)
        steps=sorted(result['evolution'][cell])
        held=[result['evolution'][cell][step]['splits']['held_view_nvs'] for step in steps]
        axes[1,0].plot(steps,[v['iou'] for v in held],'-o',ms=3,label=cell)
        axes[1,1].plot(steps,[v['valid_fraction'] for v in held],'-o',ms=3,label=cell)
    for ax,label in zip(axes.flat,('Weighted RGB above floor','Validation PSNR (dB)','Held silhouette IoU','Held valid / oracle foreground')):
        ax.set(xlabel='Optimizer updates',ylabel=label)
    axes[0,1].legend(frameon=False)
    fig.savefig(output/'trajectories.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,3),constrained_layout=True)
    for cell,r in photo.items():
        head=[(x['completed'],x['appearance_head']['moment_weight']['value']) for x in r['probes'] if 'appearance_head' in x]
        if head:
            x,y=np.array(head).T
            ax.plot(x,y,'-o',ms=3,label=cell)
    ax.set(xscale='log',xlabel='Optimizer updates',ylabel='Tensor weight norm')
    ax.legend(frameon=False)
    fig.savefig(output/'tensor-head.pdf');plt.close(fig)
    held=f['splits']['held_view_nvs']
    for mode in ('silhouette','normal','displacement'):
        fig,axes=plt.subplots(4,len(held),figsize=(9,7),constrained_layout=True)
        for i,(cell,dirpath) in enumerate(directories.items()):
            for j,c in enumerate(held):
                ax=axes[i,j];z=raster(f,dirpath,300000,c)
                hit,ref=z['reconstructed_hit'],z['oracle_hit']
                if mode=='silhouette':
                    pixels=np.full((len(hit),3),.96)
                    pixels[hit&ref]=.30;pixels[ref&~hit]=(.2,.45,.8);pixels[hit&~ref]=(.83,.27,.15)
                    ax.imshow(pixels.reshape(128,128,3))
                else:
                    key,limit=('normal_degrees',60) if mode=='normal' else ('displacement',.03)
                    valid=z['common'];pixels=np.full(len(hit),np.nan);pixels[valid]=deviations(z,valid)[key]
                    image=ax.imshow(pixels.reshape(128,128),vmin=0,vmax=limit,cmap='magma')
                ax.set(xticks=[],yticks=[])
                if j==0:ax.set_ylabel(cell)
                if i==0:ax.set_title('Camera '+c)
        if mode!='silhouette':fig.colorbar(image,ax=axes,shrink=.6)
        fig.savefig(output/f'held-{mode}.pdf');plt.close(fig)


def report(f, root, args):
    directories=scenes(f,root)
    for arch,files in f['archives'].values():
        for name,identity in files.items():
            b.check(Path(arch)/name,identity)
    receipts={cell:b.read(d/'evaluate/evaluation.json') for cell,d in directories.items()}
    for cell in b.ARMS:
        d=directories[cell]
        verification=b.read(d/'analysis/verification.json')
        b.require(verification['substantive_mismatches']==0 and verification['receipt']==b.item(d/'evaluate/evaluation.json')
                  and receipts[cell]['commit']==args.commit and receipts[cell]['freeze_sha256']==args.freeze_sha256 and
                  receipts[cell]['authorization_sha256']==args.authorization_sha256,'Unverified factorial cell')
    dest=root/'factorial'
    dest.mkdir()
    result=comparison(f,directories)
    result.update(protocol=b.PROTOCOL,commit=args.commit,freeze=args.freeze_sha256,
                  authorization=args.authorization_sha256,evolution=evolution(f,receipts,dest),
                  fixed_endpoint=300000,incident=incident(f,directories,receipts))
    result['split_support_factorial']=split_factorial(result['evolution'])
    photo=trajectories(directories,dest)
    result['cost']={cell:dict(training_seconds=photo[cell]['train_seconds'],evaluation_seconds=r['wall_seconds'],
          evaluation_work=r['observed'],peak_training_RSS=photo[cell]['peak_RSS_bytes'],
          peak_training_cuda=photo[cell]['peak_cuda_bytes']) for cell,r in receipts.items()}
    b.write(dest/'comparison.json',result)
    figures(f,directories,dest,result,photo)
    b.write(dest/'manifest.json',dict(files={p.name:b.item(p) for p in sorted(dest.iterdir())},
       cells={cell:dict(training=b.item(d/'train/training.json'),evaluation=b.item(d/'evaluate/evaluation.json'))
              for cell,d in directories.items()}))
