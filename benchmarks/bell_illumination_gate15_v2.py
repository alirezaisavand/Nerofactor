"""Bind the unstarted Gate 15 phases to a distinct freeze and admitted numeric exports."""
from pathlib import Path

from benchmarks import bell_illumination_gate15 as original

ROOT = original.ROOT
read, write, check, digest, item, require = (
    original.read, original.write, original.check, original.digest, original.item, original.require
)
PROTOCOL = 'bell-known-illumination-recovery-gate15-continuation-v2'
FREEZE = 'docs/protocols/BELL_ILLUMINATION_RECOVERY_GATE15_V2.freeze.json'
V1_SHA = 'affd0aac445c48c84f0bc56b726e9aba133001f950b0b8494e9cb260392b482e'
RESULTS = 'docs/results/publication_gate15/'
FAILURE = RESULTS+'failure-v1/publication-manifest.json'
ADMISSION = RESULTS+'offline-l1-admission-v1.json'
PHASES = ('L01','held')
SOURCES = (*original.SOURCES, original.FREEZE, FAILURE, ADMISSION,
    'benchmarks/bell_illumination_gate15_v2.py',
    'experiments/admit_bell_illumination_l1_gate15.py',
    'experiments/bell_illumination_gate15_v2.py',
    'experiments/run_bell_illumination_gate15_v2.sh',
    'docs/protocols/BELL_ILLUMINATION_RECOVERY_GATE15_V2.md',
    'tests/scientific/test_bell_illumination_gate15_v2.py',
)


def __getattr__(name):
    return getattr(original,name)


def manifest_path(failure):
    result = [Path(p) for p in failure['offline_evidence'] if Path(p).name=='external-artifacts.json']
    require(len(result)==1,'Expected one post-failure Gate 15 inventory')
    return result[0]


def definition(out):
    f = original.freeze(V1_SHA)
    f = dict(f)
    del f['reference_work']
    original_reference_count = f.pop('reference_observations_to_generate')
    failure = read(ROOT/FAILURE)
    admission = read(ROOT/ADMISSION)
    require(admission['status']=='admitted_for_gate15_continuation'
            and admission['original']['freeze_sha256']==V1_SHA
            and admission['original']['path']==f['host_output']==failure['evidence_output']
            and admission['failure_manifest']==item(ROOT/FAILURE),
            'Exact Gate 15 offline L1 admission required')
    f.update(protocol=PROTOCOL,host_output=str(out),original_freeze_sha256=V1_SHA,
             phases=list(PHASES),offline_admission=item(ROOT/ADMISSION),
             archived_roots={'prior':failure['evidence_output'],'prior_inventory':str(manifest_path(failure))},
             new_reference_work=0,new_sensitivity_work=0,archived_reference_observations=original_reference_count,
             arms={'L01':dict(f['arms']['L01'],protocol=PROTOCOL)},
             resources=dict({k:v for k,v in f['resources'].items() if not k.startswith('reference_')},
                            batch_output_bytes=9*1024**3,whole_seconds=15840),
             sources={name:digest(ROOT/name) for name in SOURCES})
    return f


def freeze(path,sha,*,verify_archives=False):
    require(path==ROOT/FREEZE and digest(path)==sha,'Foreign Gate 15 continuation freeze path or digest')
    f = read(path)
    out = Path(f['host_output'])
    require(out.resolve()==out and out.parent==Path('/home/isavand/paper/evidence')
            and out.name.startswith('bell-illumination-gate15-v2-') and f==definition(out),
            'Gate 15 continuation definition differs')
    if verify_archives:
        admitted_inputs(f,paths(f),verify_files=True)
    return f


def paths(f,native=False):
    return dict(original.paths(f,native), **{k:Path('/inputs')/k if native else Path(p)
                                            for k,p in f['archived_roots'].items()})


def authorization(f,commit,sha):
    return dict(approved=True,protocol=PROTOCOL,commit=commit,freeze_sha256=sha,host_output=f['host_output'],
                image=f['image'],backend=f['backend'],phases=f['phases'],resources=f['resources'],
                benchmark_generation_sha256=original.parent.GENERATION,researcher_admitted_dataset=True,
                O1_handoff_sha256=f['O1_handoff']['sha256'],offline_l1_admission=f['offline_admission'],
                original_freeze_sha256=V1_SHA,training_exposures=f['training_exposures']['L01'],
                L01_work=f['arms']['L01']['work'],held_work=f['held_work'],new_reference_work=0,new_sensitivity_work=0,
                maximum_execution_launches=1,CPU_pickle='Only five owned L01 roundtrips at 2k/4k/6k/8k/10k',
                historical_checkpoint_loading=False,L1_training=False,third_light_rendering=False,retries=False)


def admitted_inputs(f,p,*,verify_files=False):
    """Read distinct native and offline identities. For launch, confirm the full archived inventory."""
    check(ROOT/ADMISSION,f['offline_admission'])
    a = read(ROOT/ADMISSION)
    batch = p['prior']
    for name,key in [('authorization.json','authorization'),('freeze.json','freeze'),
                     ('references/receipt.json','reference_receipt'),('L1/recovery.json','failed_receipt')]:
        check(batch/name,a['original'][key])
    check(p['prior_inventory'],a['post_failure_inventory'])
    inventory = read(p['prior_inventory'])
    require(inventory['batch']==a['original']['path']
            and inventory['identities_recorded_after_failed_native_finalization'],
            'Post-failure artifact provenance differs')
    files = inventory['files']
    if verify_files:
        require({x.relative_to(batch).as_posix() for x in batch.rglob('*') if x.is_file()}==set(files),
                'Prior batch artifact inventory changed')
        for name,identity in files.items():
            check(batch/name,identity)
    return a,files
