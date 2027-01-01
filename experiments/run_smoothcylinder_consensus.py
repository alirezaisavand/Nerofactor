"""Frozen Smoothcylinder training screen using admitted sparse consensus targets."""
import argparse
from pathlib import Path
from shutil import copyfile
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import run_smoothcylinder_intrinsic as lifecycle
from experiments import smoothcylinder_consensus_train as native
from infrastructure.signatures import require

p = lifecycle.previous
g, ROOT = p.g, p.ROOT
FREEZE = 'docs/protocols/SMOOTHCYLINDER_CONSENSUS_SCREEN_V1.freeze.json'
PROTOCOL = 'smoothcylinder-consensus-screen-v1'
OUTPUT = Path('/home/isavand/paper/evidence/smoothcylinder-consensus-screen-v1-fefe5acf7438470d83adfadecd5affa2')
ENTRY = 'experiments/run_smoothcylinder_consensus.py'
LAUNCH = 'experiments/run_smoothcylinder_consensus.sh'
GUIDANCE = dict(start=native.base.START, end=native.base.END, peak=native.base.PEAK,
                mass_min=native.base.MASS_MIN, coherence_min=native.base.COHERENCE_MIN,
                decay='cosine', probe_every=native.base.PROBE_EVERY,
                active_updates=19000, scheduled_rays=9728000, additional_sdf_queries=0,
                normal_coordinates='world', reduction='sum_weighted_signed_cosine_residual_over_eligible_count')


if __name__ == '__mp_main__':
    p.legacy.native.activate_official()


def load_plan(digest):
    with patch.multiple(p, FREEZE=FREEZE, PROTOCOL=PROTOCOL, OUTPUT=OUTPUT):
        freeze = p.load_plan(digest)
    require(freeze['guidance'] == GUIDANCE and freeze['scoring']['nonharm'] == lifecycle.GUARDS,
            'Detached sparse orientation policy')
    return freeze


def authorization(f, commit, digest):
    with patch.multiple(p, PROTOCOL=PROTOCOL, PHASES=lifecycle.PHASES):
        return dict(p.authorization(f, commit, digest), consensus_targets=f['consensus_targets'],
                    external_normal_calls=0)


def approval(f, args, path):
    require(g.digest(path) == args.authorization_sha256
            and g.read(path) == authorization(f, args.commit, args.freeze_sha256),
            'Exact Smoothcylinder sparse screen authorization required')


def target_source(f):
    expected = f['consensus_targets']
    root = Path(expected['root'])
    path = g.check(root/'targets.json', expected['seal'])
    score = g.read(g.check(root/'evaluation.json', expected['evaluation']))
    seal = g.read(path)
    views = list(map(str, p.transfer.pair.FIT))
    require(seal['protocol'] == PROTOCOL and seal['cameras'] == views
            and score['targets'] == expected['seal'] and score['policy'] == seal['policy']
            and score['admitted'] is True and all(score['checks'].values()),
            'Consensus targets did not pass sparse admission')
    return path, g.check(root/'targets.npy', seal['file'])


def preflight(f):
    with patch.object(lifecycle, 'OUTPUT', OUTPUT):
        lifecycle.preflight(f)
    target_source(f)


def stage(f):
    sources = target_source(f)
    with patch.multiple(p, OUTPUT=OUTPUT, FREEZE=FREEZE):
        p.stage(f)
    dest = OUTPUT/'orientation'
    dest.mkdir()
    for path in sources:
        copyfile(path, dest/path.name)
        g.check(dest/path.name, g.item(path))


def native_entry():
    with patch.object(p, 'approval', approval), patch.object(p.training, 'train', native.train):
        return p.native_entry()


def verify(f, args, root):
    from experiments import score_smoothcylinder_normal as score

    check_ledger(f, root)
    bind = p.training.sphere.parent.bind_method
    adapted = bind(score.run, [
        ("prior=g.item(root/'prior-admission.json')", "prior=f['consensus_targets']"),
    ], comparison=lifecycle.compare)
    adapted(f, args, root)


def check_ledger(f, root):
    from experiments.score_sphere_nero import lines

    train = root/'T-A/train'
    ledger = g.read(train/'training.json')['orientation']
    probes = lines(train/'orientation.jsonl')
    require(ledger['target_manifest'] == f['consensus_targets']['seal']
            and ledger['steps'] == GUIDANCE['active_updates'] and ledger['rays'] == GUIDANCE['scheduled_rays']
            and 0 < ledger['eligible_weight'] <= ledger['eligible'] <= ledger['target_rays'] <= ledger['rays']
            and [x['step'] for x in probes] == [*range(native.base.START, native.base.END, native.base.PROBE_EVERY),
                                                 native.base.END-1]
            and all(0 <= x['eligible_weight'] <= x['eligible'] <= x['target_rays'] <= 512
                    and 0 <= x['loss'] <= 2 for x in probes),
            'Incomplete or detached consensus training ledger')


def launcher():
    body = lifecycle.launcher()
    for old, new in ((lifecycle.ENTRY, ENTRY), (lifecycle.FREEZE, FREEZE), (lifecycle.LAUNCH, LAUNCH),
                     ('SMOOTHCYLINDER_INTRINSIC_AUTH', 'SMOOTHCYLINDER_CONSENSUS_AUTH')):
        body = body.replace(old, new)
    rgb_mount = '--mount "type=bind,src=$rgb_i,dst=/inputs/training,readonly"'
    require(body.count(rgb_mount) == 1, 'Unexpected training mount')
    return body.replace(rgb_mount, rgb_mount + ' \\\n    --mount "type=bind,src=$out/orientation,dst=/inputs/orientation,readonly"')


def main():
    if sys.argv[1:] == ['launcher']:
        print(launcher(), end='')
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('preflight', 'stage', 'train', 'pair', 'evaluate', 'verify'))
    parser.add_argument('--arm', choices=('T-A',))
    for key in ('commit', 'freeze-sha256', 'authorization-sha256'):
        parser.add_argument('--'+key, required=True)
    parser.add_argument('--authorization', type=Path)
    args = parser.parse_args()
    f = load_plan(args.freeze_sha256)
    if args.phase in ('train', 'evaluate'):
        require(args.arm == 'T-A', 'Expected one guided T-A history')
        native_entry()(f, args)
        return
    p.transfer.base.clean(args.commit)
    approval(f, args, args.authorization or OUTPUT/'authorization.json')
    if args.phase in ('preflight', 'stage'):
        (preflight if args.phase == 'preflight' else stage)(f)
        for value in (OUTPUT, f['image'], OUTPUT/'rgb', OUTPUT/'rgb', f['outside_mask_path'], f['jit_cache_root']):
            print(value)
    elif args.phase == 'pair':
        with patch.object(p, 'OUTPUT', OUTPUT):
            p.pairing(f, args)
    else:
        verify(f, args, OUTPUT)


if __name__ == '__main__':
    main()
