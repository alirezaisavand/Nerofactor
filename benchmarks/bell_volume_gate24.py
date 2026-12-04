"""Immutable inputs and authorization for the four-case Bell volume diagnostic."""
from pathlib import Path

from benchmarks import bell_geometry_gate24 as prior

ROOT, check, read, write, item, digest, require = (
    prior.ROOT, prior.check, prior.read, prior.write, prior.item, prior.digest, prior.require)
FREEZE = 'docs/protocols/BELL_VOLUME_DIAGNOSTIC_GATE24_V1.freeze.json'
PROTOCOL = 'bell-volume-diagnostic-gate24-v1'
CASES = ('g22-15k', 'g24-15k', 'g22-300k', 'g24-300k')


def plan(sha):
    require(digest(ROOT/FREEZE)==sha, 'Foreign diagnostic freeze')
    f=read(ROOT/FREEZE)
    require(f['protocol']==PROTOCOL and f['ordered_cases']==list(CASES), 'Unexpected diagnostic cases')
    for name,identity in f['sources'].items():
        check(ROOT/name,identity)
    return f


def authorization(f, args):
    return dict(approved=True, protocol=PROTOCOL, commit=args.commit, freeze_sha256=args.freeze_sha256,
                image=f['image'], output=f['output'], ordered_cases=list(CASES),
                checkpoints={key:f['cases'][key]['inputs']['model.pth']['sha256'] for key in CASES},
                owned_cpu_checkpoint_loads=4, optimizer_updates=0, retries=0,
                limits=f['limits'], resources=f['resources'])


def approval(f,args,path):
    require(path.resolve()==path and digest(path)==args.authorization_sha256 and
            read(path)==authorization(f,args),'Exact four-case approval required')


def host_inputs(f):
    for name,identity in f['jit_cache'].items():
        check(Path(f['jit_cache_root'])/name,identity)
    for name,identity in f['inputs'].items():
        check(Path(name),identity)
    for case in f['cases'].values():
        for name,identity in case['inputs'].items():
            check(Path(case['host_paths'][name]),identity)
