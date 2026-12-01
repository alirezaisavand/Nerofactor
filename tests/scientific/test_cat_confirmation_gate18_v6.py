import ast
from contextlib import nullcontext
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import cat_confirmation_gate18_v6 as m
from experiments import cat_confirmation_gate18_v6 as run
from experiments.donut_material_recovery_v1 import illumination_preview
from infrastructure.signatures import SignatureError
from infrastructure.sphere_visuals import write_view


@pytest.fixture(scope='module')
def frozen():
    path = m.ROOT / m.FREEZE
    return m.freeze(path, m.digest(path))


@pytest.fixture(scope='module')
def data(frozen):
    return m.dataset(m.archived_root(m.paths(frozen)))


def test_only_writer_and_run_identity_change(frozen):
    old = m.original()
    assert set(frozen) - set(old) == {'failed_v5', 'evaluation_writer_failure'}
    for key in set(old) - {'protocol', 'sources', 'host_output', 'arms'}:
        assert frozen[key] == old[key], key
    for arm in m.ARMS:
        digest = sha256(m.trainer_source(arm).encode()).hexdigest()
        assert frozen['arms'][arm] == dict(old['arms'][arm], protocol=m.PROTOCOL, trainer_sha256=digest)
        if arm in m.TENSOR:
            assert digest == old['arms'][arm]['trainer_sha256']
        marker = '        sibling=None'
        comparison = "        if heterogeneous:\n            require(initial"
        end = "        storage.json(args.output/'initial.json'"
        assert m.trainer_source(arm).split(marker)[1].split(comparison)[0] == (
            m.v5.trainer_source(arm).split(marker)[1].split(comparison)[0])
        assert m.trainer_source(arm).split(end)[1] == m.v5.trainer_source(arm).split(end)[1]
    assert run.train_arm().__globals__['m'] is m
    assert run.verify_held().__globals__['m'] is m
    assert run.Acquisition.freeze is m.freeze
    m.ensure_inputs(frozen, m.paths(frozen))


def test_k1_uses_full_initialization_anchor_at_both_generated_checks(frozen):
    from infrastructure.bell_material_initial_gate13_v2 import contract

    assert frozen['construction_shader']['known_environment'] != contract()['live_effective_shader']['known_environment']
    p = m.paths(frozen)
    expected = m.read(p['initial'])
    assert expected == m.read(p[m.K1])
    source = m.trainer_source(m.K1)
    first = source.index("        initial=dict(state_sha256=state_hash(shader)")
    last = source.index("        sibling=None", first)
    arm = source.index("            require(initial==json.loads(args.arm_initial.read_text())")
    arm_end = source.index("            report['historical_arm_initial_parity_verified']", arm)
    from textwrap import dedent

    base_check = dedent(source[first:last])
    arm_check = dedent(source[arm:arm_end])
    namespace = dict(shader=object(), state_hash=lambda shader: expected['state_sha256'],
                     POLICY=frozen['policy'], require=m.require, expected_initial=expected,
                     args=SimpleNamespace(arm_initial=p[m.K1]), json=json)
    exec(base_check, namespace)
    exec(arm_check, namespace)
    assert namespace['initial'] == expected
    namespace['initial']['state_sha256'] = '0' * 64
    with pytest.raises(SignatureError, match='Cat K1 arm weights and signature differ'):
        exec(arm_check, namespace)
    namespace['state_hash'] = lambda shader: '0' * 64
    with pytest.raises(SignatureError, match='Cat K1 initial weights and signature differ'):
        exec(base_check, namespace)
    offline = run.archived.offline.verify_training
    adapted = run.training_overlay(offline, ())
    assert 'Cat K1 full initialization identity differs' in adapted.__code__.co_consts


def test_all_camera_draw_sizes_and_component_schema(frozen, data, tmp_path):
    args = SimpleNamespace(output=tmp_path, phase='Final-Chart')
    v5 = run.previous.Acquisition(frozen, {}, args)
    with pytest.raises(KeyError, match='cameras'):
        v5.evaluation_draws(0, m.PANEL[0], np.arange(1), np.zeros((8, 1, 3, 3), np.float32))
    acq = run.Acquisition(frozen, {}, args)
    acq.views = data
    for camera, count in zip(m.PANEL, frozen['support']['view_counts']):
        expected = np.broadcast_to(np.arange(count, dtype=np.float32)[None, :, None, None], (8, count, 3, 3))
        for start in range(0, count, 512):
            ids = np.arange(start, min(start + 512, count))
            acq.evaluation_draws(0, camera, ids, expected[:, ids])
        path = tmp_path / 'native-draws' / f'step-00000-camera-{camera}.npz'
        capture = m.numeric(path)
        assert capture['draws'].dtype == np.float32
        np.testing.assert_array_equal(capture['draws'], expected)
        np.testing.assert_array_equal(capture['component_reference_indices'], np.array([2, 0, 1], np.int8))
        assert acq.draw_buffer is None
    acq.storage.reconcile()
    assert len(acq.storage.sizes) == len(m.PANEL)
    acq.views = dict(data)
    camera = m.PANEL[0]
    acq.views[camera] = dict(data[camera], shader_valid=data[camera]['shader_valid'][:-1])
    with pytest.raises(SignatureError, match='admitted view count'):
        acq.evaluation_point_count(camera)


@pytest.mark.parametrize('arm', ['Final-Chart', 'K1'])
def test_generated_step_zero_evaluation_writes_maps_and_draws(frozen, data, tmp_path, arm):
    import torch

    camera = m.PANEL[0]
    view = data[camera]
    args = SimpleNamespace(output=tmp_path, phase=arm)
    acq = run.Acquisition(frozen, {}, args)
    acq.views = data
    train_tree = ast.parse(m.trainer_source(arm))
    evaluator = next(node for node in ast.walk(train_tree) if isinstance(node, ast.FunctionDef) and node.name == 'evaluate')
    calls = 0
    steps = []

    def shade(p, v, n, step, training, seed, *, export):
        nonlocal calls
        start = (calls // 8) * 512
        ids = slice(start, start + len(p))
        calls += 1
        d = view['linear_components'][ids]
        result = dict(linear_rgb=d[:, 2], linear_diffuse=d[:, 0], linear_specular=d[:, 1])
        t = view['axis'][ids]
        b = np.cross(view['normals'][ids], t)
        width = view['widths_major_minor'][ids]
        result.update(kd=view['color'][ids], metallic=view['metallic'][ids], mx=width[:, :1], my=width[:, 1:],
                      tangents=(t + 1) / 2, bitangents=(b + 1) / 2, normals=(view['normals'][ids] + 1) / 2,
                      rotation=np.broadcast_to(np.array([1., 0.]), (len(p), 2)),
                      rotation_raw=np.broadcast_to(np.array([1., .5]), (len(p), 2)))
        if arm in m.TENSOR:
            result['Q'] = width[:, :1, None]**2 * t[:, :, None] * t[:, None, :] + (
                width[:, 1:, None]**2 * b[:, :, None] * b[:, None, :])
        return {k: torch.from_numpy(np.array(value, dtype=np.float64 if k == 'Q' else np.float32, copy=True))
                for k, value in result.items()}

    def predict_outer_lights(points, directions):
        rounded = directions.numpy().astype(np.float64).reshape(128, 256, 3)
        light = acq.illumination_reference(rounded)
        return torch.from_numpy(light.astype(np.float32).reshape(-1, 3))

    tensor_plan = {'representation': m.g16.pair.d9.REPRESENTATION} if arm in m.TENSOR else None
    scope = dict(args=args, data={camera: view}, acquisition=acq, hetero=acq, heterogeneous=True,
                 storage=acq.storage, SIZE=m.SIZE, tensor_plan=tensor_plan, np=np, shade=shade,
                 known_audit=SimpleNamespace(checkpoint=lambda step, *args: steps.append(step)),
                 torch=SimpleNamespace(no_grad=torch.no_grad, manual_seed=lambda seed: None,
                                       cuda=SimpleNamespace(manual_seed_all=lambda seed: None)),
                 tensor=lambda value: torch.as_tensor(value, dtype=torch.float32), calibration=None,
                 shader=SimpleNamespace(eval=lambda: None, train=lambda: None,
                                        predict_outer_lights=predict_outer_lights),
                 field=SimpleNamespace(linear_to_srgb=lambda tensor: tensor), evaluation_scope=lambda *a: nullcontext(),
                 native_tensor_default=lambda *a: nullcontext(), calibration_scope=lambda *a: nullcontext(),
                 light_path=lambda *a: nullcontext(), write_view=write_view, require=m.require, splits=m.SPLITS,
                 report=dict(effective_lighting='CPU fixture', saved_endpoints=[]), initial=dict(variant='fixture'),
                 optimizer=None, lighting_anchor=None, progress=lambda: None, illumination_preview=illumination_preview)
    exec(compile(ast.Module(body=[evaluator], type_ignores=[]), 'cat-evaluation-fixture', 'exec'), scope)
    scope['evaluate'](0)
    assert steps == [0] and scope['report']['saved_endpoints'][0]['step'] == 0
    assert calls == 8 * ((len(view['pixel_indices']) + 511) // 512)
    assert (tmp_path / 'step-00000' / f'camera-{camera}' / 'materials.npz').is_file()
    draws = m.numeric(tmp_path / 'native-draws' / f'step-00000-camera-{camera}.npz')['draws']
    assert draws.shape == (8, len(view['pixel_indices']), 3, 3)
    np.testing.assert_array_equal(draws[0], view['linear_components'][:, [2, 0, 1]].astype(np.float32))
