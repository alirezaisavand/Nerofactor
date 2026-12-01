"""Freeze one Ambient intervention and bind its immutable control."""
from hashlib import sha256
from pathlib import Path

from benchmarks import bell_tensor_gate16_v2 as g16

ROOT, read, write, check, item, digest, require = (
    g16.ROOT, g16.read, g16.write, g16.check, g16.item, g16.digest, g16.require
)
ARM = 'Ambient-Info'
ARMS = (ARM,)
CONTROL = 'Final-Ambient'
PHASES = (ARM, 'held')
ROLES = {'L1': ARMS, 'third': ARMS}
PROTOCOL = 'bell-ambient-information-gate17-v1'
FREEZE = 'docs/protocols/BELL_AMBIENT_INFORMATION_GATE17_V1.freeze.json'
G16_SHA = 'ac9e9eac8dc9224e72bdbed5257241c5d9445a1bcf960faf88d0a1643277cb3f'
PUBLICATION = 'docs/results/publication_gate16/complete-v2/'
PROBES = 'docs/results/publication_gate17/preparation-v1/probe-geometry.json'
POLICY = dict(physical_scale=.10, scalar_scale=.05, charbonnier_epsilon=.001,
              damping_floor=1e-8, nuisance_damping_fraction=.10, tensor_damping_fraction=.25,
              gain_bounds=[2/3,3/2], radius=.16, normal_cosine_min=3**.5/2,
              grid=256, probe_clusters=12, observations_per_cluster=3,
              probe_candidate_stride=257, probe_radius=.015, probe_camera_normal_cosine=.9659258262890683,
              refresh_steps=list(range(500,10000,500)), exposure_objective='unchanged')
SOURCES = (*g16.SOURCES, g16.FREEZE, PUBLICATION+'publication-manifest.json', PROBES,
           'benchmarks/bell_information_gate17.py', 'scientific_variants/bell_information_preconditioner_gate17.py',
           'scientific_variants/donut_log_tensor_d11.py', 'experiments/bell_information_gate17.py',
           'experiments/analyze_bell_information_gate17.py', 'experiments/run_bell_information_gate17.sh',
           'docs/protocols/BELL_AMBIENT_INFORMATION_GATE17_V1.md',
           'tests/scientific/test_bell_information_gate17.py')


def __getattr__(name):
    return getattr(g16, name)


def prior():
    return g16.freeze(ROOT/g16.FREEZE,G16_SHA)


def definition(output):
    from experiments.bell_information_gate17 import trainer_source

    parent = prior()
    proof = read(ROOT/(PUBLICATION+'publication-manifest.json'))
    probes = read(ROOT/PROBES)
    require(proof['status']=='verified_complete' and proof['freeze_sha256']==G16_SHA
            and proof['evidence_output']==parent['host_output']
            and proof['phases'][CONTROL]['optimizer_returns']==10000
            and probes['support']==parent['support']['observations_and_targets_sha256']
            and len(probes['clusters'])==POLICY['probe_clusters'], 'Gate 16 control or probe geometry differs')
    count=len(probes['clusters'])
    views=sum(len(cluster['rows']) for cluster in probes['clusters'])
    refreshes=len(POLICY['refresh_steps'])
    require(views==count*POLICY['observations_per_cluster'],'Fitting cluster size differs')
    n = POLICY['grid']**2
    work = dict(fitting_points=count,fitting_view_pairs=views,refreshes=refreshes,
                incident_shadow_directions=views*n, environment_directions=views*n,
                new_primary_rays=0, predictor_points=views*refreshes,
                BRDF_point_directions=views*n*refreshes, jacobian_reverse_sweeps=3*count*refreshes,
                correction_batches_max=10000-POLICY['refresh_steps'][0], additional_reverse_sweeps_per_correction=2)
    recipe = dict(parent['arms'][CONTROL],protocol=PROTOCOL,
                  trainer_sha256=sha256(trainer_source().encode()).hexdigest())
    resources = dict(parent['resources'],whole_seconds=16200,batch_output_bytes=9*1024**3)
    inherited={key:value for key,value in parent.items()
               if key not in ('sensitivity','reference_work','max_reference_refinement','exposure_replay')}
    return dict(inherited,protocol=PROTOCOL,host_output=str(output),arms={ARM:recipe},phases=list(PHASES),
                control_freeze_sha256=G16_SHA,control_results=item(ROOT/(PUBLICATION+'publication-manifest.json')),
                control_output=parent['host_output'],resources=resources,
                reference_observations_to_generate=0,
                held_work={light:g16.g15.angular_work(19516,g16.g15.REFINE_HELD,1) for light in ROLES},
                held_roles={light:list(roles) for light,roles in ROLES.items()},
                training_schedule={ARM:['L1']},training_exposures={ARM:5120000},
                information_policy=POLICY,information_work=work,probe_geometry=item(ROOT/PROBES),
                sources={name:digest(ROOT/name) for name in SOURCES})


def freeze(path, sha):
    require(path==ROOT/FREEZE and digest(path)==sha,'Foreign Gate 17 freeze path or digest')
    f=read(path)
    output=Path(f['host_output'])
    require(output.resolve()==output and output.parent==Path('/home/isavand/paper/evidence')
            and output.name.startswith('bell-information-gate17-v1-') and f==definition(output),'Gate 17 freeze differs')
    return f


def paths(f, native=False):
    p=g16.paths(prior(),native)
    p[ARM]=Path('/inputs')/ARM if native else p[CONTROL]
    p['gate16']=Path('/inputs/gate16') if native else Path(f['control_output'])
    return p


def archives(f, p):
    require(f['control_freeze_sha256']==G16_SHA,'Archived acquisition freeze differs')
    return g16.archives(prior(),p)


def authorization(f, commit, sha):
    parent=prior()
    return dict(g16.authorization(parent,commit,sha),protocol=PROTOCOL,host_output=f['host_output'],
                phases=f['phases'],resources=f['resources'],held_work=f['held_work'],
                training_work={ARM:f['arms'][ARM]['work']},training_exposures=f['training_exposures'],
                optimizer_updates=10000,information_work=f['information_work'],information_policy=POLICY,
                Gate16_control=f['control_results'],reference_training_observations_generated=0,
                CPU_pickle='Only five freshly written checkpoints at scheduled 2k boundaries')


def control(f, p):
    """Bind the archived numeric control without opening a checkpoint."""
    proof=read(check(ROOT/(PUBLICATION+'publication-manifest.json'),f['control_results']))
    receipt=read(check(p['gate16']/CONTROL/'recovery.json',proof['phases'][CONTROL]['receipt']))
    held=read(check(p['gate16']/'held/receipt.json',proof['phases']['held']['receipt']))
    summary=read(check(p['gate16']/'analysis/summary.json',proof['files']['summary.json']))
    require(receipt['initial']==read(p[CONTROL]) and receipt['policy']==f['policy'] and receipt['matched_support']==f['support']
            and receipt['counters']==f['arms'][ARM]['work'] and receipt['effective_shader']==f['active_shader']
            and receipt['commit']==proof['execution_commit'] and receipt['status']=='complete'
            and held['lights']==f['lights'] and held['status']=='complete','Archived control is incompatible')
    return receipt,held,summary


def probe_inputs(f, pool):
    """Select those same fitting observations from the actual training pool."""
    import numpy as np

    probes=read(check(ROOT/PROBES,f['probe_geometry']))['clusters']
    rows=np.asarray([cluster['rows'] for cluster in probes],dtype=np.int64)
    require(rows.size==f['information_work']['fitting_view_pairs'] and
            len(np.unique(rows))==rows.size and rows.min()>=0 and rows.max()<len(pool['normals']),
            'Invalid fitting probe rows')
    fit=[r for r in f['support']['cameras'] if r['split']=='fitting']
    ends=np.cumsum([r['common'] for r in fit])
    cameras=np.asarray([r['camera'] for r in fit])[np.searchsorted(ends,rows,side='right')]
    np.testing.assert_array_equal(cameras,[c['cameras'] for c in probes])
    position,normal,views=(np.asarray(pool[key][rows]) for key in ('position','normals','outgoing'))
    for values,key in ((position,'positions'),(normal,'normals'),(views,'outgoing')):
        np.testing.assert_array_equal(values,[c[key] for c in probes])
    targets=pool['linear_components'][rows,2]
    require(np.isfinite(targets).all() and ((normal*views).sum(-1)>0).all(),'Invalid fitting probe radiometry or facing')
    return position,normal,views,targets


def geometry_plan(f, p):
    """Prepare the inventory from admitted fitting geometry only."""
    import numpy as np
    from scipy.spatial import cKDTree

    g=g16.g15.parent
    fit=list(map(int,g.split()['train']))
    v,_=g.g.mesh_arrays(p['oracle']/'geometry/mesh.ply')
    bounds=np.stack([v.min(0),v.max(0)]).astype(float)
    data=[g.view(c,'oracle',p,bounds)[0] for c in fit]
    position,normal,views=(np.concatenate([d[key] for d in data]) for key in ('position','normals','outgoing'))
    offsets=np.cumsum([0,*(len(d['position']) for d in data)])
    camera=np.repeat(fit,np.diff(offsets))
    raw=np.arange(0,len(position),POLICY['probe_candidate_stride'])
    eligible=np.full((len(raw),len(fit)),-1)
    for i,d in enumerate(data):
        dist,j=cKDTree(d['position']).query(position[raw])
        good=(dist<=POLICY['probe_radius'])&((d['normals'][j]*normal[raw]).sum(-1)>=POLICY['probe_camera_normal_cosine'])
        eligible[good,i]=j[good]+offsets[i]
    enough=(eligible>=0).sum(1)>=POLICY['observations_per_cluster']
    candidates,neighbors=raw[enough],eligible[enough]
    require(len(candidates)>=POLICY['probe_clusters'],'Too few eligible fitting anchors')
    # Start at the candidate furthest from the bounds center, then space
    # anchors by true Geometry distance. Ties follow ascending fitting row.
    ranking=((position[candidates]-bounds.mean(0))**2).sum(1)
    used=set()
    clusters=[]
    for i in range(POLICY['probe_clusters']):
        select=int(np.argmax(ranking))
        anchor=int(candidates[select])
        require(np.isfinite(ranking[select]),'Fitting anchor inventory exhausted')
        ranking=np.minimum(ranking,((position[candidates]-position[anchor])**2).sum(-1)) if i else (
            (position[candidates]-position[anchor])**2).sum(-1)
        ranking[select]=-np.inf
        rest=sorted(int(r) for r in neighbors[select] if r>=0 and camera[r]!=camera[anchor] and r not in used)
        chosen=[anchor]
        while len(chosen)<POLICY['observations_per_cluster']:
            require(bool(rest),'Fitting probe views exhausted')
            selected=int(np.argmin((views[rest]@views[chosen].T).max(1)))
            chosen.append(rest.pop(selected))
        used.update(chosen)
        ranking[np.isin(candidates,list(used))]=-np.inf
        clusters.append(dict(rows=chosen,cameras=camera[chosen].tolist(),positions=position[chosen].tolist(),
                             normals=normal[chosen].tolist(),outgoing=views[chosen].tolist()))
    anchors=np.array([c['rows'][0] for c in clusters])
    covered=0
    taper=0.
    for points,normals in zip(np.array_split(position,32),np.array_split(normal,32)):
        dist=((points[:,None]-position[anchors])**2).sum(-1)
        compatible=normals@normal[anchors].T>=POLICY['normal_cosine_min']
        nearest=np.where(compatible,dist,np.inf).min(1)
        covered+=int((nearest<POLICY['radius']**2).sum())
        taper+=float(np.square(1-np.minimum(nearest/POLICY['radius']**2,1)).sum())
    return dict(support=f['support']['observations_and_targets_sha256'],clusters=clusters,
                fitting_geometry_coverage=dict(total=len(position),positive_taper=covered,mean_taper=taper/len(position)),
                candidate_count=len(raw),multiview_candidate_count=len(candidates),
                source='Exact admitted fitting pixels and their geometry',
                material_or_validation_or_held_inputs_for_selection=False,scientific_launches=0)
