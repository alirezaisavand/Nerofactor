"""Gate 24 reuses the delivered Gate 22 acquisition; only geometry appearance changes."""
from pathlib import Path

from benchmarks import bell_practical_gate22_v2 as prior
from infrastructure.stage_sources import ROOT, digest
from infrastructure.signatures import require

FREEZE = 'docs/protocols/BELL_TENSOR_APPEARANCE_GATE24_V1.freeze.json'
PROTOCOL = 'bell-tensor-appearance-gate24-v1'
VARIANT = 'G_background_opacity_image_mask_L1_tensor_IDE_l2'
PARENT_SHA = '399246e93e54d992e7112c3437dc7bd0e39478e3fd30f15b561899074b768460'
read, write, check, item = prior.read, prior.write, prior.check, prior.item


def plan(sha):
    require(digest(ROOT/FREEZE) == sha, 'Gate 24 freeze digest differs')
    new = read(ROOT/FREEZE)
    require(new['protocol'] == PROTOCOL and new['variant'] == VARIANT and
            new['gate22_freeze'] == PARENT_SHA, 'Unexpected geometry experiment')
    for name, identity in new['sources'].items():
        check(ROOT/name, identity)
    parent = prior.plan(PARENT_SHA)
    require(parent['host_output'] == new['gate22_root'] and new['image'] == parent['image'] and
            parent['scientific_commit'] == new['scientific_commit'], 'Detached geometry parent')
    return dict(parent, **new)


def authorization(f, commit, sha):
    return dict(protocol=PROTOCOL, variant=VARIANT, approved=True, commit=commit, freeze_sha256=sha,
                host_output=f['host_output'], image=f['image'], phases=['train','evaluate','verify'],
                geometry_updates=300000, owned_cpu_checkpoint_steps=[1000,15000,30000,50000,300000],
                historical_checkpoint_loads=0, material_updates=0, launches=1, retries=0,
                fixed_material_work=f['fixed_material_work'], whole_seconds=f['whole_seconds'])


def dataset(f, native=False):
    root = Path(f['gate22_root'])
    staged = Path('/inputs/staged.json') if native else root/'staged.json'
    files = read(check(staged, f['baseline_files']['staged.json']))
    ids = f['splits']['train'] + f['splits']['validation']
    require(set(files) == {p for c in ids for p in (f'bell/{c}.png',f'bell/masks_train/{c}.png')},
            'Unexpected training observation inventory')
    return dict(f, train_files=files)
