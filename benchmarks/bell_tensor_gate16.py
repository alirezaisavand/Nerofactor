"""Frozen Final pair on the completed Gate 15 directional acquisition."""
from pathlib import Path
from hashlib import sha256
from types import SimpleNamespace

from benchmarks import bell_illumination_gate15_v2 as g15
from benchmarks import bell_final_tensor_v1 as pair
from benchmarks.donut_recovery_v1 import numeric

ROOT,read,write,check,item,digest,require = (
    g15.ROOT,g15.read,g15.write,g15.check,g15.item,g15.digest,g15.require
)
PROTOCOL = 'bell-directional-final-tensor-pair-gate16-v1'
FREEZE = 'docs/protocols/BELL_TENSOR_DIRECTIONAL_GATE16_V1.freeze.json'
PRIOR_SHA = '91fad29bc373e16d4a9e626448f0a24ee04171cd7c5122b2afc6e8b6484f7e08'
PRIOR_RESULTS = 'docs/results/publication_gate15/complete-v2/publication-manifest.json'
PAIR_FREEZE = 'docs/protocols/BELL_FINAL_TENSOR_PAIR_V1.freeze.json'
ARMS = pair.ARMS
STEPS = g15.STEPS
HELD = g15.HELD
CONTROLS = ('K1-L0','K1-L1','K1-L01')
ROLES = {'L1':ARMS, 'third':('truth',*CONTROLS,*ARMS)}
PHASES = (*ARMS,'held')
SHADER = g15.parent.old.SHADER
ACTIVE_SHADER = dict(SHADER,known_environment=g15.LIGHTS['L1'])
SOURCES = tuple(dict.fromkeys((*g15.SOURCES,g15.FREEZE,PRIOR_RESULTS,PAIR_FREEZE,pair.D9_RESULTS,
    'benchmarks/bell_final_tensor_v1.py','experiments/bell_final_tensor_trainer_v1.py',
    'experiments/bell_final_tensor_admission_v1.py','benchmarks/donut_tensor_d9.py',
    'benchmarks/donut_heterogeneous_metrics_v1.py','benchmarks/donut_heterogeneous_v1.py',
    'scientific_variants/donut_tensor_d8.py','scientific_variants/donut_tensor_shader_d8.py',
    'scientific_variants/donut_tensor_initialization_d9.py','benchmarks/bell_tensor_gate16.py',
    'experiments/train_bell_tensor_gate16.py','experiments/bell_tensor_held_gate16.py',
    'experiments/analyze_bell_tensor_gate16.py','experiments/run_bell_tensor_gate16.sh',
    'docs/protocols/BELL_TENSOR_DIRECTIONAL_GATE16_V1.md','tests/scientific/test_bell_tensor_gate16.py')))


def prior():
    return g15.freeze(ROOT/g15.FREEZE,PRIOR_SHA)


def definition(out):
    from experiments.train_bell_tensor_gate16 import trainer_source
    old = prior()
    published = read(ROOT/PRIOR_RESULTS)
    require(published['status']=='verified_complete' and published['freeze_sha256']==PRIOR_SHA
            and published['evidence_output']==old['host_output']
            and published['archived']['offline_L1_admission']==old['offline_admission'],
            'Completed Gate 15 identity differs')
    accepted = pair.freeze(ROOT/PAIR_FREEZE,digest(ROOT/PAIR_FREEZE))
    require(old['base_initial']==accepted['base_initial'] and old['policy']==accepted['policy']
            and all(accepted['arms'][arm]['spatial_policy'] is None for arm in ARMS)
            and SHADER['known_environment']==pair.dense.known.LIGHT_POLICY['environment'],
            'Historical construction shader changed')
    plan = old['arms']['L01']['work']
    work = dict(plan,shader_calls=plan['shader_calls']-32+2,shadow_rays=plan['shadow_rays']-(32-2)*24*1536,
                tensor_admission_predictor_calls=2,tensor_admission_reverse_sweeps=2)
    resources = dict(old['resources'],whole_seconds=25440,held_seconds=3600,held_inner_seconds=3540,
                     batch_output_bytes=17*1024**3)
    arms = {arm:dict(accepted['arms'][arm],geometry='oracle',protocol=PROTOCOL,illumination='known_Bell_v3',
                     work=work,limits=dict(accepted['arms'][arm]['limits'],**work,
                         inner_seconds=resources['inner_seconds'],output_bytes=resources['output_bytes_per_arm']),
                     trainer_sha256=sha256(trainer_source().encode()).hexdigest()) for arm in ARMS}
    return dict(old,protocol=PROTOCOL,host_output=str(out),phases=list(PHASES),arms=arms,resources=resources,
                gate15_results=item(ROOT/PRIOR_RESULTS),gate15_path=old['host_output'],
                lights={'L1':g15.LIGHTS['L1'],'third':old['reserved_unseen_illumination']},
                held_work={light:g15.angular_work(19516,g15.REFINE_HELD,len(roles)) for light,roles in ROLES.items()},
                held_roles={light:list(roles) for light,roles in ROLES.items()},
                training_schedule={arm:['L1'] for arm in ARMS},training_exposures={arm:5120000 for arm in ARMS},
                construction_shader=SHADER,active_shader=ACTIVE_SHADER,
                initialization=pair.INITIALIZATION,tensor_admission=pair.AUDIT,
                sources={name:digest(ROOT/name) for name in SOURCES})


def freeze(path,sha):
    require(path==ROOT/FREEZE and digest(path)==sha,'Foreign Gate 16 freeze path or digest')
    f=read(path)
    out=Path(f['host_output'])
    require(out.resolve()==out and out.parent==Path('/home/isavand/paper/evidence')
            and out.name.startswith('bell-tensor-gate16-') and f==definition(out),'Gate 16 freeze definition differs')
    return f


def paths(f,native=False):
    return dict(g15.paths(f,native),gate15=Path('/inputs/gate15') if native else Path(f['gate15_path']),
                **{arm:Path('/inputs')/arm if native else Path(f['arms'][arm]['initial']['path']) for arm in ARMS})


def authorization(f,commit,sha):
    return dict(approved=True,protocol=PROTOCOL,commit=commit,freeze_sha256=sha,host_output=f['host_output'],
                image=f['image'],backend=f['backend'],phases=f['phases'],resources=f['resources'],
                researcher_admitted_dataset=True,benchmark_generation_sha256=g15.parent.GENERATION,
                O1_handoff_sha256=f['O1_handoff']['sha256'],gate15_results=f['gate15_results'],
                offline_l1_admission=f['offline_admission'],held_work=f['held_work'],
                training_work={a:f['arms'][a]['work'] for a in ARMS},training_exposures=f['training_exposures'],
                optimizer_updates=20000,reference_training_observations_generated=0,maximum_execution_launches=1,
                CPU_pickle='Only the ten freshly written checkpoints at scheduled 2k boundaries, five per arm',
                historical_checkpoint_loading=False,retries=False)


def archives(f,p):
    from experiments.bell_illumination_reference_gate15 import verified_phase
    check(ROOT/PRIOR_RESULTS,f['gate15_results'])
    proof=read(ROOT/PRIOR_RESULTS)
    check(p['gate15']/'analysis/summary.json',proof['files']['summary.json'])
    for name,path in (('L01','L01/recovery.json'),('held','held/receipt.json')):
        check(p['gate15']/path,proof['phases'][name]['receipt'])
    a, inventory=g15.admitted_inputs(f,p)
    original=SimpleNamespace(**{k:a['original'][k] for k in ('commit','freeze_sha256','authorization_sha256')})
    refs=verified_phase(f,original,'references',p['prior']/'references')
    l0=g15.verified_control(f,p)
    for arm in ARMS:
        check(p[arm],{k:f['arms'][arm]['initial'][k] for k in ('bytes','sha256')})
    held=read(p['gate15']/'held/receipt.json')
    return refs, {'K1-L0':(p['L0'],l0['outputs']),
                  'K1-L1':(p['prior']/'L1',{k[3:]:v for k,v in inventory.items() if k.startswith('L1/')}),
                  'K1-L01':(p['gate15']/'L01',read(p['gate15']/'L01/recovery.json')['outputs'])},held


def directional_data(data,refs):
    from experiments.bell_illumination_reference_gate15 import reference_view
    import numpy as np
    for camera,d in data.items():
        z=reference_view(refs,d,camera)
        d['linear_components']=z['components'][1,:,0]
        d['coarse_components']=z['components'][0,:,0]
        d['full_linear_components']=np.zeros_like(d['full_linear_components'])
        d['full_linear_components'][d['pixel_indices']]=d['linear_components']
    return data


def archived_l1_held(p,held,c):
    filename=f'camera-{c}.npz'
    z=numeric(check(p['gate15']/'held'/filename,held['outputs'][filename]))
    g14=numeric(p['relit']/f'camera-{c}-relighting.npz')
    import numpy as np
    np.testing.assert_array_equal(g14['pixel_indices'],z['pixels'])
    return z['pixels'], dict(zip(CONTROLS,(g14['oracle_recovered_components_coarse_fine'],
                              z['components'][:,:,0],z['components'][:,:,1])))
