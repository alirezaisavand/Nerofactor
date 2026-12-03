"""Freeze and input identity for the Bell silhouette-supervision factorial."""
from pathlib import Path

from benchmarks import bell_geometry_gate24 as parent

ROOT, check, read, write, item, digest, require = (
    parent.ROOT, parent.check, parent.read, parent.write, parent.item, parent.digest, parent.require)
FREEZE = 'docs/protocols/BELL_MASK_TENSOR_GATE25_V1.freeze.json'
PROTOCOL = 'bell-mask-tensor-factorial-gate25-v1'
ARMS = {'25-A': 'G_RGB_only_L1', '25-B': 'G_RGB_only_L1_tensor_IDE_l2'}
CELLS = ('Gate22', 'Gate24', *ARMS)


def plan(sha):
    require(digest(ROOT/FREEZE) == sha, 'Gate 25 freeze digest differs')
    freeze = read(ROOT/FREEZE)
    require(freeze['protocol'] == PROTOCOL and freeze['variants'] == ARMS, 'Unexpected Gate 25 arms')
    for name, identity in freeze['sources'].items():
        check(ROOT/name, identity)
    inherited = parent.plan(freeze['parent_freeze'])
    require(freeze['image'] == inherited['image'], 'Runtime differs from Gate 24')
    return dict(inherited, **freeze, whole_cooperative_seconds=freeze['batch_seconds'])


def arm_plan(f, arm):
    require(arm in ARMS, 'Unknown factorial arm')
    return dict(f, host_output=str(Path(f['batch_output'])/arm), variant=ARMS[arm])


def authorization(f, commit, sha):
    return dict(approved=True, protocol=PROTOCOL, commit=commit, freeze_sha256=sha, image=f['image'],
                batch_output=f['batch_output'], arms=ARMS, ordered_arms=list(ARMS), launches=1,
                geometry_updates_per_arm=300000, owned_cpu_checkpoint_steps_per_arm=[1000,15000,30000,50000,300000],
                fixed_material_directions_each_per_arm=f['fixed_material_work']['directions_each'],
                batch_seconds=f['batch_seconds'], retries=0, material_updates=0)
