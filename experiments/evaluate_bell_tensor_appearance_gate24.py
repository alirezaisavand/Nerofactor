"""Fixed-material L1 rendering and paired file-only evaluation of the two geometry histories."""
from pathlib import Path
from collections import defaultdict
import numpy as np

from benchmarks import bell_geometry_gate24 as b
from benchmarks import bell_geometry_rgb_gate12 as rgb
from experiments import bell_illumination_reference_gate15 as quadrature
from experiments.donut_reconstructed_geometry_v1 import save


def numeric(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def receiving_view(z):
    ids = np.flatnonzero(z['valid'])
    wo = -z['directions'][ids].astype(float)
    wo /= np.linalg.norm(wo,axis=1,keepdims=True)
    return dict(pixel_indices=ids, outgoing=wo, normals=z['reconstructed_normal'][ids].astype(float),
                position=z['reconstructed_position'][ids].astype(float))


def render_true(f, out, receipt, torch, budget, progress):
    from raytracing import RayTracer
    from benchmarks.bell_geometry_e11 import mesh_arrays
    from experiments.bell_quadrature_e11e import controls
    folder = out/'300000'
    v, faces = mesh_arrays(b.check(folder/'candidate.ply',receipt['steps'][-1]['mesh']))
    tracer = RayTracer(v.astype(np.float32),faces.astype(np.int32))
    oracle, _ = mesh_arrays(b.check(Path('/inputs/oracle/mesh.ply'),f['eval_files']['mesh.ply']))
    bounds = np.stack((oracle.min(0),oracle.max(0))).astype(float)
    b.require(quadrature.m.LIGHTS['L1'] == f['acquisition_light'], 'Fixed L1 differs')
    integrate = quadrature.make_integrator(('true',))
    dest = folder/'fixed-material'; dest.mkdir()
    counts = {key:0 for key in ('independent_shadow_directions','independent_BRDF_point_directions')}
    result = dict(counters=counts, views={}, quadrature=controls())
    receipt['fixed_material'] = result
    def charge(key,count):
        counts[key] += count
        b.require(counts[key] <= f['fixed_material_work']['directions_each'], 'Fixed-material cap exceeded')
    previous = 0
    for c in f['splits']['held_view_nvs']:
        view = receiving_view(numeric(folder/'rasters'/f'{c}.npz'))
        ids = view['pixel_indices']
        if not len(ids):
            result['views'][c] = dict(points=0, refined=[], convergence=None)
            continue
        materials = {'true':rgb.analytic(view['position'],view['normals'],bounds)}
        def fetch(selected,grid,kind):
            with torch.no_grad():
                z = integrate(view,materials,selected['rows'],grid,tracer,torch,charge)
            z['components'] = np.moveaxis(z['components'],0,1)
            save(dest/f'{c}-{kind}-{grid}.npz',z)
            return z
        state, refined, gates = quadrature.paired(ids,fetch,('true',),previous,128)
        previous += len(refined)
        save(dest/f'{c}.npz',state)
        result['views'][c] = dict(points=len(ids),refined=refined,convergence=gates)
        budget(); progress()


def distribution(x):
    if not len(x): return dict(count=0)
    return dict(count=len(x),median=float(np.median(x)),p95=float(np.quantile(x,.95)),
                p99=float(np.quantile(x,.99)),maximum=float(x.max()),minimum=float(x.min()))


def deviations(z, mask):
    angles = np.degrees(np.arccos(np.clip((z['reconstructed_normal'][mask]*z['oracle_normal'][mask]).sum(1),-1,1)))
    depth = z['reconstructed_depth'][mask].astype(float)-z['oracle_depth'][mask]
    displacement = np.linalg.norm(z['reconstructed_position'][mask].astype(float)-z['oracle_position'][mask],axis=1)
    return dict(signed_depth=depth,absolute_depth=np.abs(depth),displacement=displacement,normal_degrees=angles)


def geometry_tails(f, root, old):
    held = f['splits']['held_view_nvs']
    buckets = defaultdict(list)
    for c in held:
        name = f'evaluate/300000/rasters/{c}.npz'
        base, new = numeric(b.check(old/name,f['baseline_files'][name])), numeric(root/name)
        for key in ('oracle_hit','origins','directions','oracle_position','oracle_normal','oracle_depth'):
            np.testing.assert_array_equal(base[key], new[key])
        for method,z in (('Gate22',base),('Gate24',new)):
            for support,mask in (('own_common',z['common']),('paired_common',base['common']&new['common'])):
                for key,x in deviations(z,mask).items():
                    buckets[method,support,key].append(x)
    result = {}
    for (method,support,key),values in buckets.items():
        x=np.concatenate(values)
        row=distribution(x)
        if key=='normal_degrees':row['over_30_degrees']=int((x>30).sum())
        if key=='displacement':row['over_radius']=int((x>f['quality']['radius']).sum())
        result.setdefault(method,{}).setdefault(support,{})[key]=row
    return result


def incident_counts(facing, visible):
    common=facing[0]&facing[1]
    return dict(points=len(common),direction_pairs=common.size,above_both=int(common.sum()),
                horizon_disagreement=int((facing[0]^facing[1]).sum()),
                visibility_disagreement_above_both=int(((visible[0]^visible[1])&common).sum()))


def matched_incidence(f,root,old,r):
    rows={}; j=np.arange(128)+.5;z=1-2*j/128;phi=j*np.pi*(3-np.sqrt(5))
    directions=np.stack((np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z),-1)
    for c,panel in f['incident_pixel_ids'].items():
        name=f'evaluate/300000/incident-{c}.npz'
        base=numeric(b.check(old/name,f['baseline_files'][name]))
        rasters=numeric(root/f'evaluate/300000/rasters/{c}.npz')
        np.testing.assert_array_equal(panel,base['ids'])
        np.testing.assert_array_equal(directions,base['directions'])
        ids=np.intersect1d(panel,np.flatnonzero(rasters['valid']))
        ix=np.searchsorted(panel,ids)
        old_facing,old_visible=base['facing'][:,ix],base['visible'][:,ix]
        if len(ids):
            new=numeric(root/name)
            facing,visible=new['facing'],new['visible']
            np.testing.assert_array_equal(ids,new['ids'])
            np.testing.assert_array_equal(directions,new['directions'])
            np.testing.assert_array_equal(old_visible[0],visible[0])
            expected=np.stack([rasters[k+'_normal'][ids]@directions.T>0 for k in ('oracle','reconstructed')])
            np.testing.assert_array_equal(facing,expected)
            np.testing.assert_array_equal(facing[0],old_facing[0])
            b.require(facing.dtype==visible.dtype==bool and facing.shape==visible.shape==(2,len(ids),128),
                      'Incident capture layout differs')
        else:
            facing=visible=np.zeros((2,0,128),bool)
        counts=incident_counts(facing,visible)
        b.require(r['incident_visibility'][c]==counts,'Incident counts changed')
        shared_horizon=old_facing.all(0)&facing.all(0)
        rows[c]=dict(frozen_points=len(panel),excluded=len(panel)-len(ids),Gate24=counts,
            Gate22=incident_counts(old_facing,old_visible),shared_above=int(shared_horizon.sum()),
            Gate22_disagreements_shared=int(((old_visible[0]^old_visible[1])&shared_horizon).sum()),
            Gate24_disagreements_shared=int(((visible[0]^visible[1])&shared_horizon).sum()))
    b.require(sum(2*row['Gate24']['direction_pairs'] for row in rows.values())<=f['incident_ray_cap'],
              'Incident work cap exceeded')
    return rows


def fixed_comparison(f, root, old, receipt):
    from experiments.analyze_bell_practical_joint_gate23 import residual_sums, pool_scores
    from experiments.render_bell_practical_joint_gate23 import merge
    past = Path(f['gate23_held'])
    buckets = defaultdict(list); views = {}; npoints = nref = 0
    for c in f['splits']['held_view_nvs']:
        where = root/'evaluate/300000'; z = numeric(where/'rasters'/f'{c}.npz')
        ids = np.flatnonzero(z['valid'])
        h = f['historical_rgb'][c]
        archive = numeric(b.check(past/f'camera-{c}.npz',h['prediction']))
        support = numeric(b.check(past/f'camera-{c}-support.npz',h['support']))
        np.testing.assert_array_equal(archive['pixels'],support['pixels'])
        base_ids=archive['pixels'][support['true_defined']]
        base_values=archive['components'][:,:,3][:,support['true_defined']]
        oldcapture=numeric(b.check(Path(f['reference_root'])/f'camera-{c}.npz',f['inventory'][c]['reference']))
        patch=numeric(b.check(old/f'acquisition/patches/{c}.npz',f['baseline_files'][f'acquisition/patches/{c}.npz']))
        truth=merge(oldcapture,patch,np.flatnonzero(z['oracle_hit']))
        row=receipt['fixed_material']['views'][c]
        b.require(len(ids)==row['points'], 'Changed physical support')
        views[c]=dict(raster=len(z['valid']),candidate_defined=len(ids),baseline_defined=len(base_ids),
                      paired_defined=len(np.intersect1d(ids,base_ids)),missing=int((z['oracle_hit']&~z['reconstructed_hit']).sum()),
                      excess=int((~z['oracle_hit']&z['reconstructed_hit']).sum()),invalid_common=int((z['common']&~z['valid']).sum()))
        if not len(ids):
            b.require(row==dict(points=0,refined=[],convergence=None),'Undefined angular support')
            cand=np.empty((2,0,3,3))
        else:
            folder=where/'fixed-material'
            def replay(sel,n,kind):
                cap=numeric(folder/f'{c}-{kind}-{n}.npz')
                b.require(int(cap['grid'])==n,'Detached quadrature resolution')
                return cap
            state,selected,gates=quadrature.paired(ids,replay,('true',),nref,128)
            saved=numeric(folder/f'{c}.npz')
            b.require(selected==row['refined'],'Refinement selection differs')
            for key,values in gates['true'].items():
                saved_gate=row['convergence']['true'][key]
                b.require(values['passed'] and saved_gate['passed'],'Quadrature acceptance differs')
                np.testing.assert_allclose([values[k] for k in ('maximum_rgb_difference','relative_l2')],
                    [saved_gate[k] for k in ('maximum_rgb_difference','relative_l2')],rtol=2e-12,atol=2e-14)
            for k,v in state.items():np.testing.assert_array_equal(v,saved[k])
            npoints+=len(ids); nref+=len(selected)
            cand=state['components'][:,:,0]
        for method,pix,values in (('Gate22',base_ids,base_values),('Gate24',ids,cand)):
            for scope,subset in (('own',pix),('paired',np.intersect1d(ids,base_ids))):
                ia=np.searchsorted(pix,subset);ib=np.searchsorted(truth['pixels'],subset)
                np.testing.assert_array_equal(truth['pixels'][ib],subset)
                res=values[:,ia]-truth['components'][:,ib,0]
                for j,component in enumerate(('diffuse','specular','RGB')):
                    target=truth['components'][1,ib,0,j]
                    buckets[method,scope,component].append(residual_sums(values[1,ia,j],target))
                    buckets[method,scope,component+'_coarse_fine_residual'].append(residual_sums(res[0,:,j],res[1,:,j]))
    cost=quadrature.m.angular_work(npoints,nref,1)['shadow_directions']
    work=f['fixed_material_work']
    b.require(receipt['fixed_material']['counters']=={key:cost for key in work['counters']} and
              npoints<=work['foreground_pixel_cap'] and cost<=work['directions_each'],
              'Angular work replay differs')
    scores={}
    for (method,scope,k),rows in buckets.items():
        scores.setdefault(method,{}).setdefault(scope,{})[k]=pool_scores(rows)
    return dict(views=views,scores=scores,refined_points=nref,charged_directions_each=cost)


def fitting_handoff(f, root, old, evaluation, training, verified):
    from benchmarks.bell_geometry_gate10_v1 import read_staged
    from audits.bell_calibration_e11 import rays
    endpoint=evaluation['steps'][-1]
    eligible=endpoint['SDF_gate']['passed'] and all(v['passed'] for v in endpoint['views'])
    result=dict(protocol=b.PROTOCOL,variant=b.VARIANT,geometry_quality_eligible=eligible,
                geometry_admitted=False,material_updates=0,
                mesh=endpoint['mesh'],checkpoint=training['endpoint_checkpoint'],observations={},
                training_receipt=b.item(root/'train/training.json'),evaluation_receipt=b.item(root/'evaluate/evaluation.json'),
                acquisition=f['baseline_files']['acquisition-verified.json'],
                verified_geometry=b.item(verified),material_protocol=f['downstream_recipe'])
    if eligible:
        dest=root/'material-inputs';dest.mkdir()
        cams=read_staged(b.dataset(f),old/'training')
        manifest=b.read(b.check(old/'acquisition-verified.json',f['baseline_files']['acquisition-verified.json']))
        for split in ('train','validation','held_view_nvs'):
            for c in f['splits'][split]:
                fitting=split=='train'
                group='fitting' if fitting else 'rasters'
                z=numeric(root/f'evaluate/300000/{group}/{c}.npz')
                hit,pos,n=(z[('' if fitting else 'reconstructed_')+k] for k in ('hit','position','normal'))
                directions=rays(*cams[c],128,128)[1] if fitting else z['directions']
                name=f'linear/{c}.npy'
                image=np.load(b.check(old/'acquisition'/name,manifest['files'][name]),allow_pickle=False)
                obs=b.prior.material_observations(hit,pos,n,directions,image)
                save(dest/f'{c}.npz',obs)
                result['observations'][c]=dict(split=split,eligible=len(obs['pixel_indices']),
                      nonpositive=int(hit.sum())-len(obs['pixel_indices']),file=b.item(dest/f'{c}.npz'))
    result['support_eligible']=eligible and all(x['eligible']>0 for x in result['observations'].values())
    return result


def verify(f,args,root,old,training):
    from experiments import finalize_bell_practical_gate22_v2 as archive
    from experiments import bell_geometry_gate11_verify as scientific
    for phase in ('train','evaluate'):
        b.require((root/f'{phase}-exit-code.txt').read_text().strip()=='0' and
                  (root/f'{phase}-container-absent.txt').read_text().strip()=='absent','Missing host completion')
    r=b.read(root/'evaluate/evaluation.json')
    b.require(r['variant']==b.VARIANT and r['protocol']==b.PROTOCOL and
              r['training_receipt']==b.item(root/'train/training.json'),'Foreign geometry endpoint')
    dest=root/'analysis'; dest.mkdir()
    from unittest.mock import patch
    def write_replay(path,data):
        b.require(path==dest/'verification.json','Unexpected geometry replay file')
        b.write(path,dict(data,protocol=b.PROTOCOL,variant=b.VARIANT,status='complete_verified_geometry_audit'))
    with patch.object(scientific.p,'write',write_replay):
        scientific.verify(f,args,dest,training)
    incident=matched_incidence(f,root,old,r)
    rendering=fixed_comparison(f,root,old,r)
    archive.camera_table(r,dest)
    series=archive.summarize(f,root,r)
    baseline=b.read(b.ROOT/'docs/results/publication_gate22/complete-v2/summary.json')
    archive.figures(dest,root,{'Gate 22':baseline['steps'],'Gate 24':series},r,training)
    tails=geometry_tails(f,root,old)
    handoff=fitting_handoff(f,root,old,r,training,dest/'verification.json')
    b.write(dest/'handoff-review.json',handoff)
    b.write(dest/'comparison.json',dict(protocol=b.PROTOCOL,commit=args.commit,freeze=args.freeze_sha256,
        authorization=args.authorization_sha256,training=b.item(root/'train/training.json'),
        evaluation=b.item(root/'evaluate/evaluation.json'),fixed_endpoint=300000,
        geometry=tails,true_material_L1=rendering,
        evolution=series,baseline_evolution=baseline['steps'],incident=incident,
        baseline_incident=baseline['incident_visibility'],train_seconds=training['wall_seconds'],
        evaluate_seconds=r['wall_seconds'],handoff=b.item(dest/'handoff-review.json')))
