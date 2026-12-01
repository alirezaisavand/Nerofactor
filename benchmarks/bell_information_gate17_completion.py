"""Held-only continuation of the fully trained Gate 17 history."""
from pathlib import Path
from types import SimpleNamespace

from benchmarks import bell_information_gate17 as original

ROOT, read, write, check, item, digest, require = (
    original.ROOT, original.read, original.write, original.check, original.item, original.digest, original.require
)
PROTOCOL = 'bell-ambient-information-gate17-held-v2'
FREEZE = 'docs/protocols/BELL_AMBIENT_INFORMATION_GATE17_COMPLETION_V2.freeze.json'
SOURCE_FREEZE = 'f20f609ee65d79580111ab74ff718fc6b0e71cf3b4c4760c2b9a157c2e3bdd5f'
SOURCE_COMMIT = 'cac6bf5722923e5394729b566f00d56d0a86e987'
SOURCE_AUTH = '0b09327b33564abc3244c36f34934cf79981f458b69a5071b41424366095d3dd'
ADMISSION = 'docs/results/publication_gate17/training-admission-v1/admission.json'
SOURCES = (original.FREEZE, ADMISSION, 'benchmarks/bell_information_gate17_completion.py',
           'experiments/bell_information_gate17_completion.py','experiments/run_bell_information_gate17_completion.sh',
           'tests/scientific/test_bell_information_gate17_completion.py',
           'docs/protocols/BELL_AMBIENT_INFORMATION_GATE17_COMPLETION_V2.md')


def __getattr__(name):
    return getattr(original,name)


def source_freeze():
    return original.freeze(ROOT/original.FREEZE,SOURCE_FREEZE)


def source_args():
    return SimpleNamespace(commit=SOURCE_COMMIT,freeze_sha256=SOURCE_FREEZE,authorization_sha256=SOURCE_AUTH)


def definition(out):
    base=source_freeze()
    evidence=read(ROOT/ADMISSION)
    require(evidence['status']=='verified_training_independent_held_unstarted'
            and evidence['original_commit']==SOURCE_COMMIT and evidence['original_freeze_sha256']==SOURCE_FREEZE
            and evidence['original_authorization_sha256']==SOURCE_AUTH and evidence['original_output']==base['host_output']
            and evidence['optimizer_returns']==10000,'Original training admission differs')
    return dict(base,protocol=PROTOCOL,host_output=str(out),phases=['held'],
                archived_training=base['host_output'],training_admission=item(ROOT/ADMISSION),
                resources=dict(base['resources'],whole_seconds=6600,batch_output_bytes=1024**3),
                new_optimizer_updates=0,new_checkpoint_loads=0,new_fitting_exposures=0,
                sources={name:digest(ROOT/name) for name in SOURCES})


def freeze(path,sha):
    require(path==ROOT/FREEZE and digest(path)==sha,'Foreign Gate 17 continuation freeze')
    f=read(path)
    out=Path(f['host_output'])
    require(out.resolve()==out and out.parent==Path('/home/isavand/paper/evidence')
            and out.name.startswith('bell-information-gate17-held-v2-') and f==definition(out),
            'Gate 17 continuation definition differs')
    return f


def paths(f,native=False):
    p=original.paths(f,native)
    return dict(p,trained=Path('/inputs/trained') if native else Path(f['archived_training']))


def authorization(f,commit,sha):
    return dict(approved=True,protocol=PROTOCOL,commit=commit,freeze_sha256=sha,host_output=f['host_output'],
                image=f['image'],backend=f['backend'],phases=f['phases'],training_admission=f['training_admission'],
                archived_training=f['archived_training'],resources=f['resources'],held_work=f['held_work'],
                optimizer_updates=0,checkpoint_loads=0,new_fitting_exposures=0,maximum_execution_launches=1,
                retries=False)


def admitted_training(f, p):
    evidence=read(check(ROOT/ADMISSION,f['training_admission']))
    root=p['trained']
    for name,identity in evidence['original_files'].items():
        check(root/name,identity)
    run=read(root/original.ARM/'recovery.json')
    require(run['commit']==SOURCE_COMMIT and run['freeze_sha256']==SOURCE_FREEZE
            and run['authorization_sha256']==SOURCE_AUTH and run['protocol']==original.PROTOCOL
            and run['arm']==original.ARM and run['optimizer_returns']==10000 and run['status']=='complete'
            and run['scientific_work_complete'] and run['cleanup_verified'], 'Foreign original endpoint')
    return run
