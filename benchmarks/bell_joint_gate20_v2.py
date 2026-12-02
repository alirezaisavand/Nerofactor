"""Bind only the unstarted Gate 20 work and the accepted v1 Ambient history."""
from pathlib import Path
from types import SimpleNamespace

from benchmarks import bell_joint_gate20 as original

ROOT, read, write, item, check, digest, require = (
    original.ROOT, original.read, original.write, original.item, original.check, original.digest, original.require)
AMBIENT, D2 = original.ARMS
PROTOCOL = 'bell-joint-material-illumination-gate20-continuation-v2'
FREEZE = 'docs/protocols/BELL_JOINT_MATERIAL_ILLUMINATION_GATE20_V2.freeze.json'
PARTIAL = 'docs/results/publication_gate20/partial-v1'
V1_SHA = 'a76f2867a326d7e611ab985c62c4312f6ba4dc863fc6629d8d052bbe82d33146'
V1_COMMIT = 'e756d695452b3291c6713b4bcfc84f48c0732ff2'
PHASES = (D2, 'held')
SOURCES = (original.FREEZE, PARTIAL+'/publication-manifest.json',
           'infrastructure/bell_material_initial_gate13_v2.py', 'benchmarks/bell_joint_gate20_v2.py',
           'experiments/bell_joint_gate20_v2.py', 'experiments/run_bell_joint_gate20_v2.sh',
           'tests/scientific/test_bell_joint_gate20_v2.py',
           'docs/protocols/BELL_JOINT_MATERIAL_ILLUMINATION_GATE20_V2.md')


def __getattr__(name):
    return getattr(original,name)


def v1():
    return original.freeze(ROOT/original.FREEZE,V1_SHA)


def definition(out):
    past=v1()
    manifest=ROOT/PARTIAL/'publication-manifest.json'
    proof=read(manifest)
    summary_file=check(ROOT/PARTIAL/'partial-summary.json',proof['package_files']['partial-summary.json'])
    summary=read(summary_file)
    ambient,d2=(proof['phases'][arm] for arm in original.ARMS)
    require(proof['status']=='partial_verified_Ambient_complete_D2_stopped'
            and proof['source_commit']==V1_COMMIT and proof['freeze_sha256']==V1_SHA
            and proof['host_output']==past['host_output'] and proof['runtime_image']==past['image']
            and ambient['completion']=='complete' and ambient['optimizer_returns']==10000
            and ambient['exit_code']==0 and ambient['container_absent'] and ambient['native_cleanup_verified']
            and ambient['observed_work']==past['arms'][AMBIENT]['work']
            and d2['completion']=='failed' and d2['optimizer_returns']==0 and d2['exit_code']==1
            and d2['observed_work']==dict(shader_calls=0,shadow_rays=0,component_reverse_sweeps=0)
            and d2['container_absent'] and proof['independent_held_started'] is False
            and summary['receipts'][AMBIENT]==ambient['receipt'] and summary['receipts'][D2]==d2['receipt'],
            'Expected the verified v1 Ambient endpoint and the pre-update D2 stop')
    identity=dict(commit=V1_COMMIT,freeze_sha256=V1_SHA,authorization_sha256=proof['authorization_sha256'])
    archive=dict(identity=identity,path=past['host_output'],manifest=item(manifest),
                 completion_receipt=ambient['receipt'],native_files=ambient['external_files'],
                 failed_d2_files=d2['external_files'],metadata=proof['original_metadata'],
                 held_material_exports=summary['learned_held_material_exports'],
                 numeric_light_state=summary['numeric_endpoint_hash'])
    construction=original.g13.SHADER
    original_construction=past['construction_shader']
    require(construction['known_environment']!=original_construction['known_environment']
            and {k:v for k,v in construction.items() if k!='known_environment'}==
                {k:v for k,v in original_construction.items() if k!='known_environment'},
            'D2 construction correction must alter only the historical construction environment')
    return dict(past,protocol=PROTOCOL,host_output=str(out),phases=list(PHASES),
                arms={D2:dict(past['arms'][D2],protocol=PROTOCOL)},
                training_schedule={D2:past['training_schedule'][D2]},
                training_exposures={D2:past['training_exposures'][D2]},
                construction_shader=construction,active_shader=dict(construction,illumination_mode='learned_native'),
                archived_ambient=archive,
                resources=dict(past['resources'],whole_seconds=24600,batch_output_bytes=9*1024**3),
                sources=dict(past['sources'],**{name:digest(ROOT/name) for name in SOURCES}))


def freeze(path,sha):
    require(path==ROOT/FREEZE and digest(path)==sha,'Foreign Gate 20 continuation freeze path or digest')
    f=read(path)
    out=Path(f['host_output'])
    require(out==out.resolve() and out.parent==Path('/home/isavand/paper/evidence')
            and out.name.startswith('bell-joint-gate20-v2-') and f==definition(out),
            'Gate 20 continuation definition differs')
    return f


def paths(f,native=False):
    return dict(original.paths(f,native),gate20_v1=Path('/inputs/gate20_v1' if native else f['archived_ambient']['path']))


def authorization(f,commit,sha):
    from types import FunctionType
    scope=dict(original.authorization.__globals__,ARMS=(D2,),PROTOCOL=PROTOCOL)
    common=FunctionType(original.authorization.__code__,scope)(f,commit,sha)
    return dict(common,archived_ambient=f['archived_ambient'],construction_shader=f['construction_shader'],
                optimizer_updates=10000,ambient_optimizer_updates=0,
                CPU_pickle='Only the five newly emitted D2 checkpoints at 2k/4k/6k/8k/10k')


def archived_ambient(f,p,*,check_endpoint_files=False):
    """Verify inherited provenance and its complete native receipt under v1's identity."""
    from experiments import bell_joint_held_gate20 as held

    archive=f['archived_ambient']
    root=p['gate20_v1']
    for name,identity in archive['metadata'].items():
        check(root/name,identity)
    require(archive['identity']['freeze_sha256']==digest(root/'freeze.json')
            and archive['identity']['authorization_sha256']==digest(root/'authorization.json')
            and read(root/'authorization.json')['commit']==archive['identity']['commit'],
            'Archived Ambient launch binding differs')
    for name,identity in (*archive['native_files'].items(),*archive['failed_d2_files'].items()):
        check(root/name,identity)

    arm=root/AMBIENT
    check(arm/'recovery.json',archive['completion_receipt'])
    receipt=held.training_receipt(v1(),SimpleNamespace(**archive['identity']),arm,AMBIENT)
    for camera,identity in archive['held_material_exports'].items():
        name=f'step-10000/camera-{camera}/materials.npz'
        require(receipt['outputs'][name]==identity,'Archived Ambient held identity differs')
    require(receipt['outputs']['step-10000/outer-light-state.npz']==archive['numeric_light_state'],
            'Archived Ambient light weights identity differs')
    if check_endpoint_files:
        paths=('training.jsonl','step-10000/outer-light-state.npz','step-10000/illumination.npz')
        for name in (*paths,*(f'step-10000/camera-{c}/materials.npz' for c in original.HELD)):
            check(arm/name,receipt['outputs'][name])
    return receipt
