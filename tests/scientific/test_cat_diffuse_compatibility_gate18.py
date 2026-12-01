import ast
from collections import Counter
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import bell_illumination_reference_gate15 as reference
from experiments import cat_diffuse_compatibility_gate18 as run
from infrastructure.signatures import SignatureError


@pytest.fixture(scope='module')
def frozen():
    base = run.original()
    sha = run.m.digest(run.m.ROOT / run.FREEZE)
    return base, run.freeze(sha, base), sha


def test_exact_panel_work_and_compiled_boundary(frozen):
    base, plan, sha = frozen
    source = run.diagnostic_source(base)
    ast.parse(source, feature_version=(3, 8))
    assert 'acquisition.capture(shader,tensor,torch,tensor_math,budget,light_path)' in source
    assert all(text not in source for text in ('optimizer.step()', 'torch.load(', '.fit_pool(', 'def evaluate('))
    assert plan['work']['shader_calls'] == 64 and plan['work']['shadow_rays'] == 2359296
    auth = run.authorization(plan, '0' * 40, sha)
    assert not auth['training_authorized'] and auth['checkpoint_loads'] == auth['optimizer_updates'] == 0
    args = SimpleNamespace(reference_verification_sha256=plan['reference_admission']['sha256'])
    refs, totals = run.inputs(plan, base, args, run.input_paths(base))
    assert refs.shape == (2, 24, 3, 3) and totals.shape == (32, 24, 3)
    assert plan['pixels'].index(run.WATCH_PIXEL) == 19
    with pytest.raises(SignatureError, match='Foreign Cat diagnostic freeze'):
        run.freeze(run.PARENT_SHA, base)


def test_actual_diagnostic_entrypoint_admits_archive_before_native_work(frozen, tmp_path, monkeypatch):
    base, plan, sha = frozen
    p = run.input_paths(base)
    auth = tmp_path / 'test-authorization.json'
    run.m.write(auth, run.authorization(plan, '0' * 40, sha))
    args = SimpleNamespace(commit='0' * 40, freeze_sha256=sha, authorization=auth,
                           authorization_sha256=run.m.digest(auth),
                           reference_verification_sha256=plan['reference_admission']['sha256'])
    monkeypatch.setattr(reference, 'validate_runtime', lambda paths: None)
    root = run.m.archived_root(p)
    statvfs = os.statvfs
    monkeypatch.setattr(os, 'statvfs', lambda path: SimpleNamespace(f_flag=os.ST_RDONLY)
                        if Path(path) == root else statvfs(path))

    class ReachedGeometry(Exception):
        pass

    def stop(self, setup, path):
        assert self.capture.__func__ is run.capture
        assert setup['arm_training']['work'] == run.WORK
        assert setup['reference_freeze_sha256'] == plan['reference_freeze_sha256']
        assert path == p['mesh']
        raise ReachedGeometry

    monkeypatch.setattr(run.parent.Acquisition, 'geometry', stop)
    _, old_totals = run.inputs(plan, base, args, p)
    with pytest.raises(ReachedGeometry):
        run.invoke_native(plan, base, args, p, old_totals)
    assert not args.output.exists()


def test_draw_hook_changes_diffuse_preserves_rng_and_witnesses_specular():
    import torch

    @contextmanager
    def cpu_fork(devices):
        assert devices == [0]
        with torch.random.fork_rng(devices=[]):
            yield

    class Shader:
        cfg = {'random_azimuth': True}

        def sample_diffuse_directions(self, normals, is_train):
            shape = (run.POINTS, run.DIFFUSE, 3)
            return torch.rand(shape) if is_train else torch.zeros(shape)

        def get_lights(self, points, directions, poses):
            hit = torch.zeros(directions.shape[:2], dtype=torch.bool)
            return directions, None, None, None, hit

    fake_runtime = SimpleNamespace(random=SimpleNamespace(fork_rng=cpu_fork),
                                   cuda=SimpleNamespace(manual_seed=torch.random.default_generator.manual_seed))
    shader = Shader()
    normals = torch.zeros(run.POINTS, 3)
    specular = torch.ones(run.POINTS, run.SPECULAR, 3)

    def invoke():
        diffuse = shader.sample_diffuse_directions(normals, False)
        directions = torch.cat([diffuse, specular], dim=1)
        shader.get_lights(None, directions, None)
        d, s = diffuse.mean(1), specular.mean(1)
        return dict(linear_diffuse=d, linear_specular=s, linear_rgb=d + s)

    before = torch.get_rng_state().clone()
    fixed = run.observe_draw(shader, normals, 0, False, invoke, fake_runtime, 19)
    rotated = run.observe_draw(shader, normals, 0, True, invoke, fake_runtime, 19)
    assert torch.equal(before, torch.get_rng_state())
    assert not vars(shader)
    np.testing.assert_array_equal(fixed['direction_sha256'][1], rotated['direction_sha256'][1])
    np.testing.assert_array_equal(fixed['components'][:, 1], rotated['components'][:, 1])
    assert not np.array_equal(fixed['direction_sha256'][0], rotated['direction_sha256'][0])


def test_failed_fixed_reproduction_preserves_capture_and_stops_before_rotation(frozen, tmp_path, monkeypatch):
    import torch

    _, plan, _ = frozen
    view = {key: np.zeros((run.POINTS, 3), np.float32)
            for key in ('position', 'normals', 'outgoing', 'color', 'axis')}
    view.update(shader_valid=np.ones(run.POINTS, bool), pixel_indices=np.array(plan['pixels']),
                widths_major_minor=np.zeros((run.POINTS, 2), np.float32),
                metallic=np.zeros((run.POINTS, 1), np.float32))
    written, calls = [], Counter()
    acq = SimpleNamespace(plan=plan, views={run.CAMERA: view}, args=SimpleNamespace(output=tmp_path),
                          old_totals=np.zeros((run.DRAWS, run.POINTS, 3)),
                          save_npz=lambda path, **z: written.append(path.name))
    torch_api = SimpleNamespace(manual_seed=lambda seed: None, no_grad=torch.no_grad,
                                cuda=SimpleNamespace(manual_seed_all=lambda seed: None))
    math = SimpleNamespace(frame=lambda n: None, chart_q=lambda *args: None)
    monkeypatch.setattr(run, 'evaluation_scope', lambda *args: nullcontext({'RNG_and_modes_restored': True}))
    monkeypatch.setattr(run, 'native_tensor_default', lambda *args: nullcontext())
    monkeypatch.setattr(run, 'state_hash', lambda shader: 'fixture')

    def draw(shader, normals, index, rotated, invoke, torch_api, watch_row):
        assert not rotated
        return dict(components=np.ones((run.POINTS, 3, 3), np.float32))

    def charge(key, count):
        calls[key] += count

    monkeypatch.setattr(run, 'observe_draw', draw)
    with pytest.raises(SignatureError, match='fixed RGB replay differs'):
        run.capture(acq, object(), torch.as_tensor, torch_api, math, charge, lambda *args: nullcontext())
    assert written == ['fixed.npz']
    assert calls['shader_calls'] == run.DRAWS and calls['shadow_rays'] * 2 == run.WORK['shadow_rays']


def test_replay_analysis_distinguishes_support_from_persistent_error(frozen):
    _, plan, _ = frozen
    pixels = np.array(plan['pixels'])
    row = list(pixels).index(run.WATCH_PIXEL)

    def fixture(rotated):
        values = np.full((run.DRAWS, run.POINTS, 3, 3), .02, np.float32)
        values[:, :, 1] = .001
        if not rotated:
            values[:, row, 0, :2] += .002
        values[:, :, 2] = values[:, :, :2].sum(2)
        digests = np.zeros((run.DRAWS, 2, 32), np.uint8)
        if rotated:
            digests[:, 0, 0] = np.arange(run.DRAWS)
        witness = np.zeros((run.DRAWS, run.DIFFUSE + run.SPECULAR, 3), np.float32)
        return dict(components=values, pixel_indices=pixels, direction_sha256=digests, watch_directions=witness,
                    watch_incident_RGB=witness.copy(), watch_hit=np.zeros(witness.shape[:2], bool))

    fixed, rotated = fixture(False), fixture(True)
    ref = np.stack([rotated['components'][0]] * 2).astype(np.float64)
    total = fixed['components'][:, :, 2].copy()
    report = run.analyze(plan, fixed, rotated, total, ref)
    assert all(report['checks'].values())
    assert report['evidence_supports_prospective_azimuth_audit']
    assert not report['training_admitted']
    rotated['components'][:, row, 0, :2] += .002
    rotated['components'][:, :, 2] = rotated['components'][:, :, :2].sum(2)
    persistent = run.analyze(plan, fixed, rotated, total, ref)
    assert all(persistent['checks'].values())
    assert not persistent['native_compatibility']['rotated']['total']['gate']['passed']
    assert not persistent['evidence_supports_prospective_azimuth_audit']
    rotated['direction_sha256'][0, 1, 0] = 1
    invalid = run.analyze(plan, fixed, rotated, total, ref)
    assert not invalid['checks']['identical_specular_rays']
