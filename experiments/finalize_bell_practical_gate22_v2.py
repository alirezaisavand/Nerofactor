"""File-only completion with explicit preservation of missing host training records."""
import csv
from contextlib import ExitStack
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from benchmarks import bell_practical_gate22_v2 as b
from experiments import bell_practical_gate22 as entry
from experiments import bell_practical_acquisition_gate22_v2 as acquisition
from experiments import bell_geometry_gate11_verify as geometry_verify
from experiments.analyze_bell_geometry_gate103_v3 import aggregate, geometry_points, neural_groups
from experiments.donut_reconstructed_geometry_v1 import save

COMMIT='7428c09192007e094f4b75c9485d32b184967502'
SHA='399246e93e54d992e7112c3437dc7bd0e39478e3fd30f15b561899074b768460'
AUTH='6dfc0de83e50c785f3d2fd63c20f649423fe4bc799430f832779c3c19b4b25eb'
OUTPUT='docs/results/publication_gate22/complete-v2'


def verify_training(f,args,root,out):
    entry.lifecycle.approval(root/'authorization.json',f,args)
    training=entry.lifecycle.completed_train(root/'train',f,args)
    continuation=b.read(root/'evaluation-continuation.json')
    b.require(continuation['native_training_receipt']==b.item(root/'train/training.json') and
              continuation['original_authorization']==b.item(root/'authorization.json') and
              not continuation['host_training_exit_code_known'] and
              not (root/'train-exit-code.txt').exists() and
              not (root/'train-container-absent.txt').exists(), 'Host provenance gap changed')
    staged=b.read(root/'acquisition-verified.json')
    b.require(staged['linear_masks_admitted'],'Linear masks were not admitted')
    records=b.read(b.check(root/'staged.json',staged['training_manifest']))
    from benchmarks.bell_geometry_gate10_v1 import read_staged
    cameras=read_staged(dict(f,train_files=records),root/'training')
    for c in f['splits']['train']+f['splits']['validation']:
        from PIL import Image
        name=f'linear/{c}.npy'
        rgb=np.load(b.check(root/'acquisition'/name,staged['files'][name]),allow_pickle=False)
        mask=np.asarray(Image.open(root/'training/bell/masks_train'/f'{c}.png'))>0
        b.require(np.array_equal(mask,b.linear_mask(rgb)),'Training mask differs from delivered linear image')
    b.write(out/'training-admission.json',dict(status='native_completed_training_verified_with_host_record_gap',
        original_commit=COMMIT,freeze_sha256=SHA,authorization_sha256=AUTH,
        native_receipt=b.item(root/'train/training.json'),native_artifacts_verified=len(training['artifacts']),
        optimizer_returns=training['adam_returns'],own_step1000_roundtrip=training['step_1000_gate'],
        initialization_parity=training['initial_parity_passed'],training_data_scope='123 RGB, linear masks, calibration',
        training_host_exit_code_known=False,missing_records=continuation['missing_host_training_records'],
        owned_container_absence='observed after training; see evaluation-continuation.json',
        historical_receipts_modified=False,geometry_admitted=False,continuation=b.item(root/'evaluation-continuation.json')))
    return training,cameras


def verify_incident(f,root,r,out):
    cameras=f['splits']['validation']+f['splits']['held_view_nvs']
    b.require(set(r['incident_visibility'])==set(cameras),'Incomplete visibility panel')
    j=np.arange(128)+.5
    z=1-2*j/128;phi=j*np.pi*(3-np.sqrt(5))
    directions=np.stack((np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z),axis=-1)
    queries=0
    for c in cameras:
        with np.load(root/f'evaluate/300000/rasters/{c}.npz',allow_pickle=False) as rasters:
            valid=np.flatnonzero(rasters['valid'])
            ids=valid[np.linspace(0,len(valid)-1,min(64,len(valid)),dtype=int)]
            expected_facing=np.stack([rasters[role+'_normal'][ids]@directions.T>0
                                      for role in ('oracle','reconstructed')])
        with np.load(root/f'evaluate/300000/incident-{c}.npz',allow_pickle=False) as z:
            above,visible=z['facing'],z['visible']
            b.require(above.dtype==visible.dtype==bool and above.shape==visible.shape==(2,len(ids),128)
                      and np.array_equal(ids,z['ids']) and np.array_equal(directions,z['directions'])
                      and np.array_equal(above,expected_facing),'Visibility inputs or horizon changed')
            common=above[0]&above[1]
            b.require(r['incident_visibility'][c]==dict(points=len(ids),direction_pairs=common.size,
                above_both=int(common.sum()),horizon_disagreement=int((above[0]^above[1]).sum()),
                visibility_disagreement_above_both=int(((visible[0]^visible[1])&common).sum())),
                'Visibility count replay differs')
            queries+=visible.size
    b.require(queries<=f['incident_ray_cap'],'Incident work cap exceeded')
    b.write(out/'incident-verification.json',dict(status='verified',queries=queries,
        cameras=r['incident_visibility'],visibility_was_not_retraced=True,
        scope='64 deterministic valid correspondences per validation/held view; 128 shared world directions'))


def fitting_inventory(f,root,cameras,staged):
    from audits.bell_calibration_e11 import rays
    folder=root/'joint-fitting'
    folder.mkdir()
    inventory={}
    for c in f['splits']['train']:
        _,directions=rays(*cameras[c],128,128)
        name=f'linear/{c}.npy'
        rgb=np.load(b.check(root/'acquisition'/name,staged['files'][name]),allow_pickle=False)
        with np.load(root/f'evaluate/300000/fitting/{c}.npz',allow_pickle=False) as z:
            obs=b.material_observations(z['hit'],z['position'],z['normal'],directions,rgb)
            save(folder/f'{c}.npz',obs)
            inventory[c]=dict(eligible=len(obs['pixel_indices']),miss=int((~z['hit']).sum()),
                nonpositive=int(z['hit'].sum())-len(obs['pixel_indices']),file=b.item(folder/f'{c}.npz'))
    return inventory


def verify_acquisition(f,root,out):
    staged=b.read(root/'acquisition-verified.json')
    receipt=b.read(b.check(root/'acquisition/receipt.json',staged['receipt']))
    masks=b.read(b.check(root/'segmentation-verification.json',staged['segmentation']))
    b.require(receipt['status']=='complete' and receipt['cleanup_verified'] and masks['linear_masks_admitted'],
              'Acquisition or segmentation incomplete')
    expected_work=b.light.angular_work(8275,11,1)['shadow_directions']
    b.require(receipt['counters']==dict(independent_shadow_directions=expected_work,
              independent_BRDF_point_directions=expected_work),'Acquisition work changed')
    all_gates=[]
    quantized=[]
    from PIL import Image
    for c in range(128):
        for group,suffix in (('patches','npz'),('linear','npy'),('images','png')):
            name=f'{group}/{c}.{suffix}'
            b.check(root/'acquisition'/name,staged['files'][name])
            if c<10:b.check(root/'acquisition'/name,f['reused_files']['acquisition/'+name])
        rays,_,old,ids=acquisition.rows(f,Path(f['acquisition'])/'geometry',Path(f['reference_root']),c)
        patch=acquisition.numeric(root/f'acquisition/patches/{c}.npz')
        rgb,png,gates=b.assemble(rays['hit'],old,patch)
        b.require(np.array_equal(rgb,np.load(root/f'acquisition/linear/{c}.npy',allow_pickle=False)) and
                  np.array_equal(png,np.asarray(Image.open(root/f'acquisition/images/{c}.png'))) and
                  b.mask_diagnostics(rgb,png,rays['hit'])==masks['cameras'][str(c)],'Acquisition replay changed')
        lost=np.flatnonzero(b.linear_mask(rgb).ravel()&~b.image_mask(png).ravel())
        if len(lost):quantized.append(dict(camera=c,pixel_ids=lost.tolist(),linear_RGB=rgb.reshape(-1,3)[lost].tolist()))
        all_gates.extend(gates.values())
    b.write(out/'acquisition.json',dict(status='complete_verified_acquisition',cameras=128,new_observations=8275,
        reused_cameras=list(range(10)),reused_files=30,refinements=11,component_convergence_gates=len(all_gates),
        max_absolute=max(x['maximum_rgb_difference'] for x in all_gates),
        max_relative=max(x['relative_l2'] for x in all_gates),quantization_losses=quantized,
        exact_black_foreground=sum(x['exact_black_foreground'] for x in masks['cameras'].values()),
        linear_mismatches=sum(x['linear']['mismatches'] for x in masks['cameras'].values()),
        work=receipt['counters'],linear_masks_admitted=True,files=b.item(root/'acquisition-verified.json')))


def summarize(f,root,r):
    rows=[]
    for row in r['steps']:
        splits={}
        for name,views in dict(fitting=row['fitting'],validation=[x for x in row['views'] if x['split']=='validation'],
                              held_view_nvs=[x for x in row['views'] if x['split']=='held_view_nvs']).items():
            splits[name]=dict(aggregate(views),point_distributions=geometry_points(
                root/'evaluate'/str(row['step']),views,name=='fitting',Path(f['acquisition'])/'geometry'))
        folder=root/'evaluate'/str(row['step'])
        groups,coexist=neural_groups(row,folder,f)
        vertices=np.load(folder/'raw-world-vertices.npy',allow_pickle=False)
        faces=np.load(folder/'raw-faces.npy',allow_pickle=False)
        with np.load(folder/'face-domain.npz',allow_pickle=False) as z:
            keep=z['retained'];reasons,counts=np.unique(z['reason'],return_counts=True)
        a,c,d=(vertices[faces[:,i]] for i in range(3))
        area=np.linalg.norm(np.cross(c-a,d-a),axis=1)/2
        domain=dict(reason_counts={str(k):int(v) for k,v in zip(reasons,counts)},
            raw_retained_area=float(area[keep].sum()),raw_excluded_area=float(area[~keep].sum()),
            candidate_area=float(sum(row['topology_after']['component_areas'])))
        rows.append(dict(step=row['step'],splits=splits,domain=domain,negative_extension=row['negative_extension'],
            topology=row['topology_after'],cleanup=row['cleanup'],geometry=row['geometry'],SDF_gate=row['SDF_gate'],
            neural_groups=groups,mesh_volume_coexistence=coexist,
            quality_by_camera=[{k:v[k] for k in ('camera','passed','silhouette_iou','matched_fraction_oracle')}
                               for v in row['views']]))
    return rows


def camera_table(receipt,out):
    rows=[]
    for checkpoint in receipt['steps']:
        for v in checkpoint['fitting']+checkpoint['views']:
            rows.append(dict(step=checkpoint['step'],camera=v['camera'],split=v['split'],oracle=v['oracle'],
                reconstructed=v['reconstructed'],common=v['common'],valid=v['matched_support'],
                missing=v['oracle_only'],excess=v['reconstruction_only'],facing_failures=v['facing_failures'],
                distance_failures=v['distance_failures'],normal_failures=v['normal_failures'],grazing_common=v['common_grazing'],
                IoU=v['silhouette_iou'],valid_fraction=v['matched_fraction_oracle'],
                depth_abs_p95=v['absolute_depth_error']['p95'],normal_p95=v['signed_normal_error_degrees']['p95'],
                displacement_max=v['surface_displacement']['maximum'],normal_max=v['signed_normal_error_degrees']['maximum'],
                passed=v['passed']))
    with (out/'per-camera.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)


def figures(out,root,series,r,training):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,3,figsize=(12,6.5),constrained_layout=True)
    panels=[('fitting','iou','Fitting pooled IoU'),('held_view_nvs','iou','Held pooled IoU'),
        ('held_view_nvs','normal_degrees','Held signed normal p95 (degrees)'),
        ('fitting','recall','Fitting recall'),('held_view_nvs','displacement','Held displacement p95'),
        ('held_view_nvs','correspondence','Held valid correspondence / oracle hits')]
    for ax,(split,key,label) in zip(axes.flat,panels):
        for title,rows in series.items():
            y=[x['splits'][split]['point_distributions'][key]['p95'] if key in ('normal_degrees','displacement')
               else x['splits'][split][key] for x in rows]
            ax.plot(range(4),y,'-o',label=title,ms=3)
        ax.set_xticks(range(4),['15k','30k','50k','300k']);ax.set_ylabel(label);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7)
    fig.savefig(out/'geometry-evolution.pdf');fig.savefig(out/'geometry-evolution.png',dpi=190);plt.close(fig)
    endpoint=r['steps'][-1]
    fig,axes=plt.subplots(6,3,figsize=(8,13),constrained_layout=True)
    for row,view in enumerate(endpoint['views']):
        with np.load(root/f"evaluate/300000/rasters/{view['camera']}.npz",allow_pickle=False) as z:
            oracle,recon=z['oracle_hit'],z['reconstructed_hit'];common=oracle&recon
            rgb=np.ones((128**2,3))*.95;rgb[common]=.35
            rgb[oracle&~recon]=[.15,.3,.85];rgb[recon&~oracle]=[.9,.2,.1]
            axes[row,0].imshow(rgb.reshape(128,128,3))
            depth=np.full(128**2,np.nan);depth[common]=abs(z['reconstructed_depth'][common]-z['oracle_depth'][common])
            normal=np.full(128**2,np.nan)
            normal[common]=np.degrees(np.arccos(np.clip((z['oracle_normal'][common]*z['reconstructed_normal'][common]).sum(1),-1,1)))
            im1=axes[row,1].imshow(depth.reshape(128,128),vmin=0,vmax=.03,cmap='magma')
            im2=axes[row,2].imshow(normal.reshape(128,128),vmin=0,vmax=60,cmap='magma')
            axes[row,0].set_ylabel(f"Camera {view['camera']}")
            for ax in axes[row]:ax.set_xticks([]);ax.set_yticks([])
    for ax,title in zip(axes[0],['Support · blue missing, red excess','Absolute depth error','Signed normal error (degrees)']):ax.set_title(title,fontsize=8)
    fig.colorbar(im1,ax=axes[:,1],shrink=.4);fig.colorbar(im2,ax=axes[:,2],shrink=.4)
    fig.savefig(out/'endpoint-errors.pdf');fig.savefig(out/'endpoint-errors.png',dpi=190);plt.close(fig)
    import json
    fig,axes=plt.subplots(1,3,figsize=(11,3),constrained_layout=True)
    samples={name:[] for name in ('signed_depth','displacement','normal_degrees')}
    for v in endpoint['views']:
        with np.load(root/f"evaluate/300000/rasters/{v['camera']}.npz",allow_pickle=False) as z:
            if v['split']!='held_view_nvs':continue
            common=z['oracle_hit']&z['reconstructed_hit']
            samples['signed_depth'].append(z['reconstructed_depth'][common].astype(float)-z['oracle_depth'][common])
            samples['displacement'].append(np.linalg.norm(z['reconstructed_position'][common].astype(float)-z['oracle_position'][common],axis=1))
            samples['normal_degrees'].append(np.degrees(np.arccos(np.clip((z['oracle_normal'][common]*z['reconstructed_normal'][common]).sum(1),-1,1))))
    distribution_rows=[]
    for ax,(key,values) in zip(axes,samples.items()):
        x=np.sort(np.concatenate(values));y=np.arange(1,len(x)+1)/len(x)
        ax.plot(x,y);ax.set(xlabel=key.replace('_',' '),ylabel='Common held foreground CDF');ax.grid(alpha=.2)
        distribution_rows.append(dict(quantity=key,count=len(x),mean=float(x.mean()),median=float(np.median(x)),
            p95=float(np.quantile(x,.95)),p99=float(np.quantile(x,.99)),minimum=float(x.min()),maximum=float(x.max())))
    fig.savefig(out/'held-error-distributions.pdf');fig.savefig(out/'held-error-distributions.png',dpi=190);plt.close(fig)
    with (out/'held-error-distributions.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(distribution_rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(distribution_rows)
    trace=[json.loads(line) for line in (root/'train/mask-components.jsonl').read_text().splitlines()]
    b.require(len(trace)==15006 and all(np.isfinite([x['foreground'],x['background'],x['total']]).all() for x in trace),
              'Invalid mask loss trajectory')
    fig,ax=plt.subplots(figsize=(7,3),constrained_layout=True)
    for k,label in [('weighted_foreground','Foreground'),('weighted_background','Background')]:
        ax.plot([x['completed']/1000 for x in trace],[max(x[k],1e-12) for x in trace],label=label,lw=.6)
    ax.set(xlabel='Completed updates (thousands)',ylabel='Weighted mask loss',yscale='log');ax.legend()
    fig.savefig(out/'mask-loss.pdf');fig.savefig(out/'mask-loss.png',dpi=190);plt.close(fig)


def main():
    f=b.plan(SHA);root=Path(f['host_output']);out=b.ROOT/OUTPUT;out.mkdir(parents=True)
    args=SimpleNamespace(commit=COMMIT,freeze_sha256=SHA,authorization_sha256=AUTH)
    with patch.object(entry,'b',b),patch.object(entry,'acquisition',acquisition),ExitStack() as stack:
        entry.bindings(stack,f,args)
        training,cameras=verify_training(f,args,root,out)
        verify_acquisition(f,root,out)
        r=b.read(root/'evaluate/evaluation.json')
        b.require(r['training_receipt']==b.item(root/'train/training.json'),'Detached evaluation')
        verification=root/'analysis';verification.mkdir()
        writer=b.write
        def write_replay(path,data):
            writer(path,dict(data,status='complete_verified_same_acquisition_geometry',protocol=b.PROTOCOL,
                            variant=b.VARIANT,host_training_records='missing; separate native admission required'))
        with patch.object(b.geometry,'write',write_replay):
            geometry_verify.verify(f,args,verification,training)
    verify_incident(f,root,r,out)
    rows=summarize(f,root,r)
    endpoint=r['steps'][-1]
    eligible=all(x['passed'] for x in endpoint['views']) and endpoint['SDF_gate']['passed']
    staged=b.read(root/'acquisition-verified.json')
    support=fitting_inventory(f,root,cameras,staged) if eligible else {}
    eligible=eligible and bool(support) and all(x['eligible']>0 for x in support.values())
    b.write(root/'handoff-review.json',dict(protocol=b.PROTOCOL,variant=b.VARIANT,step=300000,
        geometry_and_support_eligible=eligible,fitting_inventory=support,admitted=False,material_updates=0,
        source=COMMIT,training=b.item(root/'train/training.json'),evaluation=b.item(root/'evaluate/evaluation.json'),
        verification=b.item(verification/'verification.json'),separate_training_admission=b.item(out/'training-admission.json'),
        acquisition=b.item(root/'acquisition-verified.json'),checkpoint=training['endpoint_checkpoint'],
        mesh=b.item(root/'evaluate/300000/candidate.ply'),incident_visibility=r['incident_visibility'],quality=f['quality']))
    comparisons={
        'O0 · broad, foreground-only':b.read(b.ROOT/'docs/results/publication_gate103/results-v2/summary.json')['steps'],
        'O1 · broad, oracle masks':b.read(b.ROOT/'docs/results/publication_gate11/results-v1/prepared-comparison-summary.json')['steps'],
        'L1 · image-derived masks':rows}
    b.write(out/'summary.json',dict(protocol=b.PROTOCOL,source_commit=COMMIT,freeze_sha256=SHA,steps=rows,
        geometry_and_support_eligible=eligible,primary_endpoint=300000,incident_visibility=r['incident_visibility'],
        per_view_endpoint=endpoint['views'],
        runtime=dict(training_seconds=training['wall_seconds'],evaluation_seconds=r['wall_seconds'],
                     training_RSS=training['peak_RSS_bytes'],training_CUDA=training['peak_cuda_allocated_bytes']),
        observed_work=r['observed'],training_receipt=b.item(root/'train/training.json'),
        evaluation_receipt=b.item(root/'evaluate/evaluation.json'),handoff_candidate=b.item(root/'handoff-review.json'),
        broad_comparator_sources={name:b.item(b.ROOT/name) for name in (
            'docs/results/publication_gate103/results-v2/summary.json',
            'docs/results/publication_gate11/results-v1/prepared-comparison-summary.json')}))
    table=[]
    for method,steps in comparisons.items():
        for row in steps:
            for split,record in row['splits'].items():
                table.append(dict(method=method,step=row['step'],split=split,**{k:record[k] for k in (
                    'iou','precision','recall','extra','missing','correspondence')},
                    displacement_p95=record['point_distributions']['displacement']['p95'],
                    normal_p95=record['point_distributions']['normal_degrees']['p95']))
    with (out/'comparisons.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(table[0]),lineterminator='\n');writer.writeheader();writer.writerows(table)
    camera_table(r,out)
    figures(out,root,comparisons,r,training)
    b.write(out/'artifact-manifest.json',dict(root=str(root),source_commit=COMMIT,freeze_sha256=SHA,
        original_host_training_exit_code_known=False,capture='post-evaluation offline inventory',
        external_files={str(p.relative_to(root)):b.item(p) for p in sorted(root.rglob('*')) if p.is_file()},
        report_files={str(p.relative_to(out)):b.item(p) for p in sorted(out.iterdir()) if p.is_file()},
        reporter=b.item(Path(__file__).resolve())))
    print(out/'summary.json')


if __name__=='__main__':main()
