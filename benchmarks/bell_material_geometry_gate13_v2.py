"""Fresh Gate 13 definition: strict numerical initialization, distinct light tag."""
from hashlib import sha256
from pathlib import Path
from benchmarks import bell_material_geometry_gate13 as base
from infrastructure.bell_material_initial_gate13_v2 import contract,valid_record

PROTOCOL='bell-authenticated-O1-known-light-material-gate13-v2'
FREEZE='docs/protocols/BELL_MATCHED_MATERIAL_GATE13_V2.freeze.json'
FAILURE='docs/results/publication_gate13/failure-v1/artifact-manifest.json'
V1_SHA='0f3b48a894cad4d88539d2e8f16a5ce96383406a2ca3cb9c44d4bb2d9bd67aa3'
SOURCES=tuple(dict.fromkeys((*base.SOURCES,base.FREEZE,FAILURE,
    'infrastructure/bell_material_initial_gate13_v2.py','benchmarks/bell_material_geometry_gate13_v2.py',
    'experiments/train_bell_material_geometry_gate13_v2.py','experiments/analyze_bell_material_geometry_gate13_v2.py',
    'experiments/run_bell_material_geometry_gate13_v2.sh','tests/scientific/test_bell_material_geometry_gate13_v2.py',
    'docs/protocols/BELL_MATCHED_MATERIAL_GATE13_V2.md')))


def __getattr__(name):return getattr(base,name)


def definition(out):
    from experiments.train_bell_material_geometry_gate13_v2 import trainer_source
    base.require(base.digest(base.ROOT/base.FREEZE)==V1_SHA,'Preserve the failed v1 freeze unchanged')
    f=base.definition(out);f.update(protocol=PROTOCOL,initial_identity=contract(),
        prior_failed_batch=base.item(base.ROOT/FAILURE),prior_freeze_sha256=V1_SHA,
        sources={n:base.digest(base.ROOT/n) for n in SOURCES})
    for recipe in f['arms'].values():
        recipe.update(protocol=PROTOCOL,trainer_sha256=sha256(trainer_source().encode()).hexdigest())
    return f


def freeze(path,sha):
    base.require(path==base.ROOT/FREEZE and base.digest(path)==sha,'Gate 13 v2 freeze differs')
    f=base.read(path);out=Path(f['host_output'])
    base.require(out.resolve()==out and out.parent==Path('/home/isavand/paper/evidence') and
                 out.name.startswith('bell-material-gate13-v2-') and f==definition(out),'Gate 13 v2 definition differs')
    for stage,pin in base.PINS.items():base.baseline(stage,pin)
    return f


def authorization(f,commit,sha):
    return dict(base.authorization(f,commit,sha),protocol=PROTOCOL,initial_identity=f['initial_identity'],
                prior_failed_batch=f['prior_failed_batch'])


def completed(batch,arm,f,commit,sha,auth_sha):
    r=base.read(batch/arm/'recovery.json')
    base.require((batch/f'{arm}-exit-code.txt').read_text().strip()=='0' and
        (batch/f'{arm}-container-absent.txt').read_text().strip()=='absent' and r['status']=='complete' and
        r['scientific_work_complete'] and r['cleanup_verified'] and r['optimizer_returns']==10000 and
        r['commit']==commit and r['freeze_sha256']==sha and r['authorization_sha256']==auth_sha and
        r['protocol']==PROTOCOL and r['counters']==f['arms'][arm]['work'] and
        [x['step'] for x in r['saved_endpoints']]==base.STEPS and r['known_lighting_audit']['learned_module_calls']==0,
        'Incomplete/foreign Gate 13 v2 history')
    valid_record(r['initial'],base.read(Path(f['base_initial']['path'])))
    witness=base.read(batch/arm/'initialization-witness.json')
    base.require(witness['passed'] and witness['live_state_unchanged'] and
        witness['actual_state_sha256']==r['initial']['state_sha256'] and
        witness['projected_state_sha256']==r['initial']['anchor_projection_sha256'] and
        witness['excluded_state_keys']==f['initial_identity']['excluded_state_keys'], 'Missing initialization proof')
    for name,item in r['outputs'].items():base.check(batch/arm/name,item)
    base.require(base.digest(batch/arm/'photometric-indices.u32le')==f['support']['photometric_index_sha256'],
                 'Photometric stream differs')
    if arm=='K1-O1':
        first=base.read(batch/'K1-Oracle/recovery.json')
        base.require(first['initial']==r['initial'] and
            base.digest(batch/arm/'sampling-tapes.jsonl')==base.digest(batch/'K1-Oracle/sampling-tapes.jsonl'),
            'Full live initial states or actual sampling tapes differ')
    return r
