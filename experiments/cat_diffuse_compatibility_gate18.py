"""Diagnostic-only replay of the original Cat Final-Chart compatibility panel."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
import signal
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import cat_confirmation_gate18_v4 as m
from benchmarks.bell_known_l2_v1 import verify_routes
from benchmarks.neural_observation_e16 import POLICY, compatibility
from experiments import cat_confirmation_gate18_v4 as parent
from experiments.bell_illumination_reference_gate15 import validate_runtime
from experiments.bell_neural_material_e16 import state_hash
from experiments.donut_reconstructed_geometry_v1 import interrupted
from infrastructure.material_recovery_e13_evaluation import native_tensor_default
from infrastructure.sphere_replay import evaluation_scope

PROTOCOL = 'cat-diffuse-compatibility-diagnostic-gate18-v1'
FREEZE = 'docs/protocols/CAT_DIFFUSE_COMPATIBILITY_GATE18_V1.freeze.json'
PARENT_SHA = '0275e289dd333f75660954b207078cba1fcbcb011119c1ec97434a4a384c20ae'
FAILURE = 'docs/results/publication_gate18/launch-failure-v4/replay.json'
ARM, CAMERA, WATCH_PIXEL = 'Final-Chart', 58, 12857
DRAWS, POINTS, DIFFUSE, SPECULAR = 32, 24, 512, 1024
SPEC_SEED, AZIMUTH_SEED = 900000, 1900000
FIXED_ATOL, SPECULAR_ATOL = 1e-6, 1e-7
KEYS = ('linear_diffuse', 'linear_specular', 'linear_rgb')
CONDITIONS = ('fixed', 'rotated')
WORK = dict(shader_calls=2 * DRAWS, shadow_rays=2 * DRAWS * POINTS * (DIFFUSE + SPECULAR),
            component_reverse_sweeps=0, tensor_admission_predictor_calls=0, tensor_admission_reverse_sweeps=0)
RESOURCES = dict(gpu=0, cpu_threads=4, host_memory_gib=64, pids=128, cuda_allocator_fraction=.25,
                 arm_seconds=480, inner_seconds=420, verifier_seconds=60, whole_seconds=600,
                 output_bytes=64 * 1024**2, kill_grace=30)
SOURCES = (
    m.FREEZE, FAILURE, 'experiments/cat_diffuse_compatibility_gate18.py',
    'experiments/run_cat_diffuse_compatibility_gate18.sh',
    'tests/scientific/test_cat_diffuse_compatibility_gate18.py',
    'docs/protocols/CAT_DIFFUSE_COMPATIBILITY_GATE18_V1.md',
    'infrastructure/sphere_replay.py', 'benchmarks/neural_observation_e16.py',
)


def original():
    return m.freeze(m.ROOT / m.FREEZE, PARENT_SHA)


def diagnostic_source(base):
    source = parent.old.training.trainer_source(ARM)
    m.require(sha256(source.encode()).hexdigest() == base['arms'][ARM]['trainer_sha256'],
              'Foreign archived Cat trainer')
    start = '        # No training gradient or state update enters this independent parity gate.\n'
    end = '        run_with_cleanup(work,torch)\n'
    m.require(source.count(start) == source.count(end) == 1 and source.index(start) < source.index(end),
              'Unexpected Cat compatibility boundary')
    source = (source[:source.index(start)]
              + "        report['diagnostic'] = run_with_cleanup(\n"
              + "            lambda: acquisition.capture(shader,tensor,torch,tensor_math,budget,light_path),torch)\n"
              + source[source.index(end) + len(end):])
    return parent.old.replace(source, (
        ('''        if known_audit:
            report['known_lighting_audit']=known_audit.final(acquisition.route_plan(bound['work'],tensor_plan is not None),
                                                           freeze['steps'])''',
         "        report['known_lighting_audit'] = acquisition.audit_routes()"),
        ("            hetero.freeze(args.freeze,args.freeze_sha256)\n"
         "            hetero.dataset(freeze,args.benchmark,args.admission,args.verification)",
         "            require(report['optimizer_returns'] == 0 and report['saved_endpoints'] == [],"
         " 'Cat diagnostic produced training outputs')"),
    ))


def definition(out, base):
    failure = m.read(m.ROOT / FAILURE)
    m.require(failure['freeze_sha256'] == PARENT_SHA and failure['source_output'] == base['host_output']
              and failure['camera'] == CAMERA and len(failure['pixels']) == POINTS
              and WATCH_PIXEL in failure['pixels'] and failure['optimizer_returns'] == 0,
              'Unexpected Cat failed compatibility panel')
    return dict(protocol=PROTOCOL, host_output=str(out), previous_freeze_sha256=PARENT_SHA,
                reference_freeze_sha256=base['reference_freeze_sha256'],
                reference_admission=base['reference_admission'], reference=failure['reference'],
                prior_run=m.item(m.ROOT / FAILURE), image=base['image'], backend=base['backend'],
                camera=CAMERA, pixels=failure['pixels'], watch_pixel=WATCH_PIXEL, conditions=list(CONDITIONS),
                seed_specular=list(range(SPEC_SEED, SPEC_SEED + DRAWS)),
                seed_rotated_diffuse=list(range(AZIMUTH_SEED, AZIMUTH_SEED + DRAWS)),
                fixed_replay_atol=FIXED_ATOL, paired_specular_atol=SPECULAR_ATOL,
                compatibility_absolute=base['policy']['compatibility_absolute'],
                compatibility_relative=base['policy']['compatibility_relative'],
                resources=RESOURCES, work=WORK, optimizer_updates=0, checkpoint_loads=0,
                primary_rays=0, camera_decodes=0, independent_integrations=0,
                trainer_sha256=sha256(diagnostic_source(base).encode()).hexdigest(),
                sources={key: m.digest(m.ROOT / key) for key in SOURCES})


def freeze(sha, base):
    path = m.ROOT / FREEZE
    m.require(m.digest(path) == sha, 'Foreign Cat diagnostic freeze')
    f = m.read(path)
    out = Path(f['host_output'])
    m.require(out.resolve() == out and out.parent == Path('/home/isavand/paper/evidence')
              and out.name.startswith('cat-diffuse-compatibility-gate18-v1-') and f == definition(out, base),
              'Cat diagnostic freeze differs')
    return f


def authorization(f, commit, sha):
    return dict(approved=True, launch_count=1, retry=False, training_authorized=False,
                checkpoint_loads=0, camera_decodes=0, primary_rays=0, independent_integrations=0,
                optimizer_updates=0, commit=commit, freeze_sha256=sha, **{
                    key: f[key] for key in ('protocol', 'host_output', 'reference', 'reference_freeze_sha256',
                                            'image', 'backend', 'work', 'resources', 'prior_run')})


def observe_draw(shader, normals, draw, rotated, invoke, torch, watch_row):
    """Observe exactly the directions and incident RGB that enter one native shade."""
    diffuse = shader.sample_diffuse_directions
    lights = shader.get_lights
    observed = []
    m.require(not ({'sample_diffuse_directions', 'get_lights'} & vars(shader).keys()),
              'Unexpected existing Cat shading override')

    def sample_diffuse(n, is_train):
        m.require(n is normals and not is_train and shader.cfg['random_azimuth'],
                  'Unexpected diffuse sampler inputs')
        with torch.random.fork_rng(devices=[0]):
            torch.cuda.manual_seed(AZIMUTH_SEED + draw)
            return diffuse(n, True)

    def record_lights(points, directions, poses):
        m.require(not observed and directions.shape == (POINTS, DIFFUSE + SPECULAR, 3),
                  'Expected exactly one full Cat shadow batch per call')
        result = lights(points, directions, poses)
        rays = directions.cpu().numpy()
        observed.append(dict(direction_sha256=np.stack([
            np.frombuffer(sha256(np.ascontiguousarray(block).tobytes()).digest(), np.uint8)
            for block in (rays[:, :DIFFUSE], rays[:, DIFFUSE:])]),
            watch_directions=rays[watch_row], watch_incident_RGB=result[0][watch_row].cpu().numpy(),
            watch_hit=result[4][watch_row].cpu().numpy()))
        return result

    if rotated:
        shader.sample_diffuse_directions = sample_diffuse
    shader.get_lights = record_lights
    try:
        values = invoke()
    finally:
        del shader.get_lights
        if rotated:
            del shader.sample_diffuse_directions
    m.require(len(observed) == 1, 'Missing Cat native direction witness')
    observed[0]['components'] = np.stack([values[k].cpu().numpy() for k in KEYS], axis=1)
    return observed[0]


def capture(acquisition, shader, tensor, torch, tensor_math, budget, light_path):
    first = acquisition.views[CAMERA]
    valid = np.flatnonzero(first['shader_valid'])
    ix = valid[np.linspace(0, len(valid) - 1, POINTS).astype(int)]
    pixels = first['pixel_indices'][ix]
    np.testing.assert_array_equal(pixels, acquisition.plan['pixels'])
    watch_row = int(np.flatnonzero(pixels == WATCH_PIXEL).item())
    p, n, wo = (tensor(first[key][ix]) for key in ('position', 'normals', 'outgoing'))
    widths = tensor(first['widths_major_minor'][ix])
    metallic, kd, axis = (tensor(first[key][ix]) for key in ('metallic', 'color', 'axis'))
    initial = state_hash(shader)
    reports = {}
    for condition in CONDITIONS:
        saved = []
        with evaluation_scope(shader, torch, np) as scope, torch.no_grad(), native_tensor_default(torch), \
                light_path('compatibility', DRAWS):
            # Preserve the original evaluation-mode flags, seed resets and proposal seeds.
            for draw in range(DRAWS):
                seed = SPEC_SEED + draw
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                budget('shader_calls', 1)
                budget('shadow_rays', POINTS * (DIFFUSE + SPECULAR))
                u = tensor_math.frame(n)
                q = tensor_math.chart_q(*widths.split(1, dim=1), axis, u)
                saved.append(observe_draw(shader, n, draw, condition == 'rotated',
                    lambda: shader.shade_tensor(p, n, wo, q, u, kd, metallic, seed, False), torch, watch_row))
        acquisition.save_npz(acquisition.args.output / (condition + '.npz'), pixel_indices=pixels,
                             **{key: np.stack([row[key] for row in saved]) for key in saved[0]})
        m.require(scope['RNG_and_modes_restored'] and state_hash(shader) == initial,
                  'Cat compatibility replay changed RNG, mode or weights')
        if condition == 'fixed':
            fixed_totals = np.stack([row['components'][:, 2] for row in saved])
            error = float(abs(fixed_totals - acquisition.old_totals).max())
            m.require(error <= acquisition.plan['fixed_replay_atol'],
                      f'Cat fixed RGB replay differs by {error:.9g}; preserve fixed capture')
        reports[condition] = scope
    return dict(scopes=reports, material_and_light_state_sha256=initial)


def invoke_native(plan, base, args, p, old_totals):
    frozen = dict(base, resources=dict(base['resources'], inner_seconds=RESOURCES['inner_seconds'],
                                       output_bytes_per_arm=RESOURCES['output_bytes']),
                  arms={ARM: dict(base['arms'][ARM], protocol=PROTOCOL, work_ceiling=WORK,
                                  trainer_sha256=plan['trainer_sha256'])})
    bindings = SimpleNamespace(ARMS=(ARM,), TENSOR=(ARM,), g16=m.g16, require=m.require,
                               read=m.read, digest=m.digest, support_work=lambda *_: WORK,
                               authorization=lambda _, commit, sha: authorization(plan, commit, sha))
    runtime = parent.old.bind(parent.Acquisition.runtime, m=bindings)

    class Acquisition(parent.Acquisition):
        capture = capture

        def runtime(self, args):
            self.plan = plan
            self.old_totals = old_totals
            return runtime(self, args)

        def audit_routes(self):
            routes = self.light_audit.routes
            planned = dict.fromkeys(routes, 0)
            planned['compatibility'] = 2 * DRAWS
            verify_routes(routes, planned)
            return routes

    run = parent.bind(parent.train_arm(), trainer_source=lambda arm: diagnostic_source(base),
                      Acquisition=Acquisition)
    args.phase = ARM
    run(frozen, args, p)


def metrics(samples, reference, absolute, relative, pixels):
    coarse, fine = reference
    result, residual, allowance = {}, {}, {}
    for j, name in enumerate(('diffuse', 'specular', 'total')):
        a = samples[:, :, j].astype(np.float64)
        r = fine[:, j]
        g = abs(r - coarse[:, j])
        mean = a.mean(0)
        se = a.std(0, ddof=1) / np.sqrt(len(a))
        residual[name] = mean - r
        allowance[name] = POLICY['compatibility_SE_multiplier'] * se + g + POLICY['float32_guard']
        limit = absolute + allowance[name]
        failed = abs(residual[name]) > limit
        gate = compatibility(a, r, g, absolute, relative)
        m.require(failed.sum() == gate['component_failures'], 'Cat channel check replay differs')
        result[name] = dict(gate=gate, native_mean=mean.tolist(), signed_error=residual[name].tolist(),
                            standard_error=se.tolist(), original_channel_limit=limit.tolist(),
                            failed_channels=[dict(pixel=int(p), channels=[k for k, bad in zip('RGB', row) if bad])
                                             for p, row in zip(pixels, failed) if row.any()])
    return result, residual, allowance


def analyze(plan, fixed, rotated, original_totals, reference):
    pixels = np.array(plan['pixels'])
    for z in (fixed, rotated):
        np.testing.assert_array_equal(z['pixel_indices'], pixels)
        comp = z['components']
        m.require(comp.shape == (DRAWS, POINTS, 3, 3) and comp.dtype == np.float32
                  and (comp >= 0).all() and np.array_equal(comp[:, :, 2], comp[:, :, :2].sum(2))
                  and z['direction_sha256'].shape == (DRAWS, 2, 32)
                  and z['direction_sha256'].dtype == np.uint8
                  and z['watch_directions'].shape == z['watch_incident_RGB'].shape == (DRAWS, DIFFUSE + SPECULAR, 3)
                  and z['watch_hit'].shape == (DRAWS, DIFFUSE + SPECULAR),
                  'Cat native capture shape, type or component sum differs')
    args = (reference, plan['compatibility_absolute'], plan['compatibility_relative'], pixels)
    fixed_stats, residual, allowance = metrics(fixed['components'], *args)
    rotated_stats, _, _ = metrics(rotated['components'], *args)
    replay_error = float(abs(fixed['components'][:, :, 2] - original_totals).max())
    spec_error = float(abs(fixed['components'][:, :, 1] - rotated['components'][:, :, 1]).max())
    fixed_hashes, rotated_hashes = (z['direction_sha256'] for z in (fixed, rotated))
    checks = dict(
        archived_reproduction=replay_error <= plan['fixed_replay_atol'],
        original_red_green_failure=fixed_stats['total']['failed_channels'] == [
            dict(pixel=WATCH_PIXEL, channels=['R', 'G'])] and fixed_stats['total']['gate']['precision_adequate'],
        identical_specular_rays=np.array_equal(fixed_hashes[:, 1], rotated_hashes[:, 1]),
        identical_watch_specular_rays=np.array_equal(fixed['watch_directions'][:, DIFFUSE:],
                                                    rotated['watch_directions'][:, DIFFUSE:]),
        identical_watch_specular_hit_mask=np.array_equal(fixed['watch_hit'][:, DIFFUSE:],
                                                        rotated['watch_hit'][:, DIFFUSE:]),
        reproduced_specular_RGB=spec_error <= plan['paired_specular_atol'],
        fixed_azimuth_reproduced=len(np.unique(fixed_hashes[:, 0], axis=0)) == 1,
        rotated_azimuth_varied=len(np.unique(rotated_hashes[:, 0], axis=0)) == DRAWS,
    )
    failed = abs(residual['total']) > plan['compatibility_absolute'] + allowance['total']
    # Attribute only when the diffuse excess by itself exceeds the original
    # channel margin and the specular residual fits the numerical/SE allowance.
    diffuse_support = bool(failed.any()
                           and (residual['diffuse'][failed] > plan['compatibility_absolute']
                                + allowance['total'][failed]).all()
                           and (abs(residual['specular'][failed]) <= allowance['specular'][failed]).all())
    return dict(protocol=PROTOCOL, camera=CAMERA, watch_pixel=WATCH_PIXEL, pixels=pixels.tolist(),
                checks={k: bool(v) for k, v in checks.items()}, archived_total_replay_max_abs=replay_error,
                paired_specular_RGB_max_abs=spec_error,
                paired_watch_specular_incident_max_abs=float(abs(fixed['watch_incident_RGB'][:, DIFFUSE:]
                                                                 - rotated['watch_incident_RGB'][:, DIFFUSE:]).max()),
                native_compatibility={'fixed': fixed_stats, 'rotated': rotated_stats},
                independent_reference=dict(components=['diffuse', 'specular', 'total'],
                                           coarse=reference[0].tolist(), fine=reference[1].tolist(),
                                           signed_fine_minus_coarse=(reference[1] - reference[0]).tolist()),
                fixed_diffuse_explains_failed_channels=diffuse_support,
                evidence_supports_prospective_azimuth_audit=bool(all(checks.values()) and diffuse_support
                                                               and rotated_stats['total']['gate']['passed']),
                radial_strata_randomized=False, training_admitted=False)


def input_paths(base, native=False):
    return dict(m.paths(base, native), failed_v4=Path('/inputs/failed_v4') if native else Path(base['host_output']))


def inputs(plan, base, args, p):
    m.ensure_inputs(base, p)
    old = m.read(m.check(m.ROOT / FAILURE, plan['prior_run']))
    for name, identity in old['artifacts'].items():
        m.check(p['failed_v4'] / name, identity)
    root = m.archived_root(p)
    admission = parent.admitted_reference(base, args, root, m.ROOT / m.ADMISSION)
    receipt = m.read(m.check(root / 'receipt.json', admission['reference_receipt']))
    path = root / f'view-{CAMERA}.npz'
    view = m.numeric(m.check(path, receipt['outputs'][path.name]))
    rows = np.linspace(0, len(view['pixel_indices']) - 1, POINTS).astype(int)
    old_capture = m.numeric(p['failed_v4'] / ARM / 'native-reference-gate.npz')
    reference = view['components'][:, rows, 0]
    np.testing.assert_array_equal(old_capture['pixel_indices'], plan['pixels'])
    np.testing.assert_array_equal(view['pixel_indices'][rows], plan['pixels'])
    np.testing.assert_array_equal(reference[:, :, 2], np.stack([old_capture['coarse'], old_capture['reference']]))
    return reference, old_capture['native_draws']


def verify(plan, args, batch, reference, old_totals):
    m.require((batch / 'container-absent.txt').read_text().strip() == 'absent'
              and (batch / 'exit-code.txt').read_text().strip() == '0'
              and (batch / 'image-id.txt').read_text().strip() == plan['image']
              and m.digest(batch / 'freeze.json') == args.freeze_sha256, 'Incomplete Cat diagnostic batch')
    root = batch / ARM
    receipt = m.read(root / 'recovery.json')
    m.require(receipt['protocol'] == plan['protocol'] and receipt['status'] == 'complete'
              and receipt['cleanup_verified'] and receipt['commit'] == args.commit
              and receipt['freeze_sha256'] == args.freeze_sha256
              and receipt['authorization_sha256'] == args.authorization_sha256
              and receipt['benchmark_sha256'] == plan['reference']['sha256']
              and receipt['historical_arm_initial_parity_verified']
              and receipt['backend'] == plan['backend'] and receipt['counters'] == WORK
              and receipt['optimizer_returns'] == 0 and receipt['saved_endpoints'] == []
              and receipt['elapsed_seconds'] < RESOURCES['inner_seconds']
              and receipt['diagnostic']['material_and_light_state_sha256'] == receipt['initial']['state_sha256']
              and set(receipt['diagnostic']['scopes']) == set(CONDITIONS)
              and all(row['RNG_and_modes_restored'] for row in receipt['diagnostic']['scopes'].values()),
              'Cat diagnostic receipt differs from freeze')
    m.require(set(receipt['outputs']) == {'fixed.npz', 'rotated.npz', 'initial.json'}
              and set(path.name for path in root.iterdir() if path.is_file())
              == set(receipt['outputs']) | {'recovery.json'}, 'Unexpected Cat diagnostic output')
    m.require(sum(path.stat().st_size for path in batch.rglob('*') if path.is_file()) < RESOURCES['output_bytes'],
              'Cat diagnostic storage cap exceeded')
    for name, identity in receipt['outputs'].items():
        m.check(root / name, identity)
    result = analyze(plan, *(m.numeric(root / (c + '.npz')) for c in CONDITIONS), old_totals, reference)
    result.update(commit=args.commit, freeze_sha256=args.freeze_sha256, authorization_sha256=args.authorization_sha256,
                  native_receipt=m.item(root / 'recovery.json'), captured_outputs=receipt['outputs'], work=WORK)
    m.write(batch / 'analysis.json', result)
    m.require(sum(path.stat().st_size for path in batch.rglob('*') if path.is_file()) < RESOURCES['output_bytes'],
              'Cat diagnostic storage cap exceeded after verification')
    m.require(all(result['checks'].values()), 'Cat diagnostic replay or sample-pairing check failed; preserve analysis')
    print(batch / 'analysis.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('preflight', 'native', 'verify'))
    for key in ('commit', 'freeze-sha256', 'authorization-sha256'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--authorization', type=Path)
    args = parser.parse_args()
    base = original()
    plan = freeze(args.freeze_sha256, base)
    batch = Path(plan['host_output'])
    if args.phase != 'preflight':
        args.authorization = Path('/authorization.json') if args.phase == 'native' else batch / 'authorization.json'
    m.require(re.fullmatch('[0-9a-f]{40}', args.commit) and args.authorization is not None
              and m.digest(args.authorization) == args.authorization_sha256
              and m.read(args.authorization) == authorization(plan, args.commit, args.freeze_sha256),
              'Exact Cat diagnostic approval required')
    args.reference_verification_sha256 = plan['reference_admission']['sha256']
    args.freeze = m.ROOT / FREEZE
    p = input_paths(base, args.phase == 'native')
    if args.phase == 'native':
        validate_runtime((args.authorization, *p.values()))
    reference, old_totals = inputs(plan, base, args, p)
    if args.phase == 'preflight':
        m.require(not batch.exists() and batch.parent.is_dir(), 'Fresh Cat diagnostic output required')
        print(batch, plan['image'], *(f'{host}\t/inputs/{key}' for key, host in p.items()), sep='\n')
    elif args.phase == 'native':
        invoke_native(plan, base, args, p, old_totals)
    else:
        verify(plan, args, batch, reference, old_totals)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupted)
    main()
