"""Data binding and bounded panel for the Sphere Stage-II 2x2 diagnostic."""
import argparse
from pathlib import Path

import numpy as np

from benchmarks import sphere_pair as pair
from benchmarks import bell_dense_known_l2_v1 as dense
from experiments import sphere_stage2_held as sphere
from experiments import sphere_stage2_held_continuation as held
from experiments import sphere_stage2_joint_plan as parent
from experiments import report_sphere_stage2_held_continuation as archived
from infrastructure.signatures import require

g = parent.g
ROOT = parent.ROOT
BASE = '44b72181ffb8d4f316933dd191a56283f1b040c6'
PROTOCOL = 'sphere-stage2-identifiability-v3'
FREEZE = 'docs/protocols/SPHERE_STAGE2_IDENTIFIABILITY_V3.freeze.json'
OUTPUT = Path('/home/isavand/paper/evidence/sphere-stage2-identifiability-v3-186b61697d23472292777d88a971535c')
ARMS = {'B-K': ('beckmann', 'fixed'), 'B-L': ('beckmann', 'learned'),
        'C-K': ('cycles', 'fixed'), 'C-L': ('cycles', 'learned')}
TRAINING_CAMERAS = pair.FIT + pair.VAL
PANEL_PER_CAMERA = 32
INCIDENCE_EDGES = (.35, .65, .85)
PROBE_PER_VIEW = 6
PROBE_VIEWS = tuple(pair.FIT[i] for i in (0, 22, 44, 66))
COMPONENTS = ('diffuse', 'specular', 'RGB')
ROLES = ('estimated', 'original', 'rotated')
PERTURBATIONS = {'major': .10, 'minor': .10, 'angle_degrees': 10.,
                 'red': .05, 'green': .05, 'blue': .025, 'metallic': .04}
NATIVE_AUTHORED = dict(draws=512, cumulative_draws=[32, 64, 128, 256, 512],
                       absolute=.001, relative=.02, randomized_diffuse_azimuth=True,
                       specular_seed_start=900000, diffuse_azimuth_seed_start=1900000)
NATIVE_AUTHORED_ERROR = 'Native HDR authored-material reproducibility/precision failed'
REPLAY_SECONDS = 600
FAIL_STEP = 115
REPLAY_ERROR = 'Nonfinite parameter gradient: rotation_predictor.6.bias'
LIMITS = dict(pretraining_directions=0, held_directions=24_000_000_000,
              pretraining_light_slots=0, held_light_slots=72_000_000_000,
              native_compatibility_calls=0, native_compatibility_shadow_slots=0,
              replay_optimizer_updates=FAIL_STEP, replay_attempts=FAIL_STEP+1,
              replay_shadow_slots=91_693_056, replay_shader_calls=126,
              training_updates_per_arm=10_000, observations_per_update=512,
              owned_checkpoint_reads_per_arm=5, other_checkpoint_reads=0, retries=0)
RESOURCES = dict(reuse_seconds=1200, replay_seconds=REPLAY_SECONDS, arm_seconds=9000, held_seconds=28800,
                 verification_seconds=3600, whole_seconds=75000, kill_grace=30,
                 GPU=0, CPUs=4, RAM_GiB=64, swap_GiB=0, allocator_fraction=.25,
                 pids=128, shared_memory_GiB=2, phase_output_GiB=8, batch_output_GiB=36)


def evenly_spaced(ids, count):
    """Deterministic midpoint quantiles in row-major raster order."""
    return ids[((2*np.arange(count)+1)*len(ids))//(2*count)]


def select_panel(pixel_ids, cosine, count=PANEL_PER_CAMERA):
    bins = np.searchsorted(INCIDENCE_EDGES, cosine, side='right')
    groups = [pixel_ids[bins == i] for i in range(len(INCIDENCE_EDGES)+1)]
    require(len(pixel_ids) >= count and np.array_equal(pixel_ids, np.unique(pixel_ids)),
            'Insufficient or unordered Oracle candidates')
    allocations = [0]*len(groups)
    while sum(allocations) < count:
        for i, group in enumerate(groups):
            if allocations[i] < len(group) and sum(allocations) < count:
                allocations[i] += 1
    return np.sort(np.concatenate([evenly_spaced(group, n) for group, n in zip(groups, allocations) if n]))


def subset(z, rows):
    return {k: value[rows] for k, value in z.items()}


def observations():
    """Only file reads and the established CPU primary-ray scene. No BRDF renders."""
    accepted = parent.frozen(ROOT/parent.FREEZE, held.PARENT_FREEZE)
    config = accepted['receivers']['N-A']
    poses = {str(c): [pose.tolist(), k.tolist()] for c, pose, k in pair.calibration()
             if c in TRAINING_CAMERAS}
    cfg = dict(config, held_calibration=poses)
    counts = dict(oracle_primary_rays=0)

    def charge(name, n):
        counts[name] += n

    v, faces, candidates = sphere.oracle_views(cfg, {'oracle': Path(cfg['oracle_path'])}, charge)
    views, admissions = {}, {}
    for c in TRAINING_CAMERAS:
        view = candidates[c]
        _, eligible = sphere.fixed(view, np.ones(len(view['pixel_indices']), bool))
        source = Path(cfg['data_root'])/f'rgb/{c}.npy'
        asset = cfg['data_files'][f'rgb/{c}.npy']
        raster = np.load(g.check(source, asset), allow_pickle=False)
        rgb = raster.reshape(-1, 3)[view['pixel_indices']]
        require(raster.shape == (270, 270, 3) and raster.dtype == np.float64
                and np.isfinite(rgb).all() and (rgb >= 0).all(), 'Invalid archived target raster')
        cosine = (view['normals']*view['outgoing']).sum(1)
        ids = select_panel(view['pixel_indices'][eligible], cosine[eligible])
        rows = np.searchsorted(view['pixel_indices'], ids)
        views[c] = dict(subset(view, rows), linear_rgb=rgb[rows])
        admissions[str(c)] = dict(source_raster=asset, candidates=len(eligible),
                                  undefined_tangent=int((~eligible).sum()), pixels=ids.tolist(),
                                  incidence_counts=np.bincount(np.searchsorted(INCIDENCE_EDGES, cosine[rows],
                                                                               side='right'), minlength=4).tolist())
    fitting_incidence = np.sum([admissions[str(c)]['incidence_counts'] for c in pair.FIT], axis=0)
    require(np.min(fitting_incidence) >= len(pair.FIT)*4, 'Panel lacks incidence diversity')
    require(counts['oracle_primary_rays'] == 90*1024, 'Oracle preparation ray budget drift')
    return accepted, v, faces, views, admissions, counts


def probes(views):
    return [(c, views[c]['pixel_indices'][evenly_spaced(np.arange(PANEL_PER_CAMERA), PROBE_PER_VIEW)])
            for c in PROBE_VIEWS]


def perturb(field, normals, parameter, sign):
    """Gauge-independent signed director perturbation, with one-sided green."""
    d = {k: v.copy() for k, v in field.items()}
    amount = PERTURBATIONS[parameter]*sign
    if parameter == 'angle_degrees':
        angle = np.deg2rad(amount)
        d['axis'] = np.cos(angle)*d['axis'] + np.sin(angle)*np.cross(normals, d['axis'])
    elif parameter in ('major', 'minor'):
        d['widths_major_minor'][:, int(parameter == 'minor')] *= np.exp(amount)
    elif parameter == 'metallic':
        d['metallic'] += amount
    else:
        d['color'][:, ('red', 'green', 'blue').index(parameter)] += amount
    require((d['color'] >= 0).all() and (d['color'] <= 1).all()
            and (d['metallic'] >= 0).all() and (d['metallic'] <= 1).all()
            and (d['widths_major_minor'] > .04).all() and (d['widths_major_minor'] < 1).all()
            and (np.diff(d['widths_major_minor'], axis=1) < 0).all(), 'Perturbation left the physical domain')
    return d


def index_sha256():
    return dense.index_hash(len(pair.FIT)*PANEL_PER_CAMERA,6033,10000,512)


def archive_identities(accepted):
    r = accepted['receivers']['N-A']
    old = held.OUTPUT
    verdict = g.read(old/'verification.json')
    receipt = g.read(g.check(old/'receipt.json', verdict['native_receipt']))
    require(verdict['status'] == receipt['status'] == 'complete'
            and verdict['commit'] == archived.COMMIT and verdict['freeze_sha256'] == archived.FREEZE
            and verdict['authorization_sha256'] == archived.AUTH
            and (old/'host-exit-code.txt').read_text().strip() == '0', 'Unverified held source')
    require(receipt['validation_admitted'], 'Unadmitted aligned HDR quadrature')
    files = {}
    for c in pair.HELD:
        for prefix in ('view', 'oracle'):
            name = f'N-A/held/{prefix}-{c}.npz'
            files[name] = receipt['outputs'][name]
            g.check(old/name, files[name])
    require(g.item(Path(r['oracle_path'])) == r['oracle_identity']
            and g.item(Path(r['HDR_path'])) == r['HDR_identity'], 'Unrecognized Oracle or HDR')
    return dict(held_root=str(old), held_files=files, verification=g.item(old/'verification.json'),
                held_receipt=verdict['native_receipt'], held_commit=archived.COMMIT, held_freeze=archived.FREEZE,
                original_reference_root=accepted['reference_root'], reference_seal=accepted['reference_seal'],
                oracle=dict(path=r['oracle_path'], identity=r['oracle_identity']),
                hdr=dict(path=r['HDR_path'], identity=r['HDR_identity']))


def write_inputs(destination):
    from shutil import copyfile

    accepted, v, triangles, data, counts, charges = observations()
    archive = archive_identities(accepted)
    config = accepted['receivers']['N-A']
    destination.mkdir()
    (destination/'initial').mkdir()
    for name in ('initial/base.json', 'initial/ambient.json'):
        copyfile(g.check(Path(config['data_root'])/name, config['data_files'][name]), destination/name)
    np.savez(destination/'geometry.npz', vertices=v, faces=triangles)
    for c, view in data.items():
        np.savez(destination/f'{c}.npz', **view)
    sizes = {x.relative_to(destination).as_posix(): g.item(x) for x in destination.rglob('*') if x.is_file()}
    return dict(archive=archive, path=str(destination), files=sizes, selection=counts, charges=charges,
                fitting_observations=len(pair.FIT)*PANEL_PER_CAMERA, index_sha256=index_sha256(),
                probes={str(c): ids.tolist() for c, ids in probes(data)})


def authorization(f, commit, digest):
    return dict(approved=True, source_commit=commit, freeze_sha256=digest, launches=1, execution=f)


def verify_inputs(f):
    path = Path(f['panel']['path'])
    for name, identity in f['panel']['files'].items():
        g.check(path/name, identity)
    require(index_sha256() == f['panel']['index_sha256'], 'Fitting permutation changed')
    require(f['panel']['archive'] == archive_identities(parent.frozen(ROOT/parent.FREEZE, held.PARENT_FREEZE)),
            'Archived source identity changed')
    for c in TRAINING_CAMERAS:
        with np.load(path/f'{c}.npz', allow_pickle=False) as z:
            d = f['panel']['selection'][str(c)]
            np.testing.assert_array_equal(z['pixel_indices'], d['pixels'])
            for k in ('position', 'normals', 'outgoing', 'linear_rgb'):
                require(z[k].shape == (PANEL_PER_CAMERA, 3) and np.isfinite(z[k]).all(), 'Detached view rows')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seal-panel', type=Path)
    args = parser.parse_args()
    if args.seal_panel:
        panel = write_inputs(args.seal_panel)
        g.write(args.seal_panel.parent/(args.seal_panel.name+'-manifest.json'), panel)
    else:
        verify_inputs(g.read(ROOT/FREEZE))


if __name__ == '__main__':
    main()
