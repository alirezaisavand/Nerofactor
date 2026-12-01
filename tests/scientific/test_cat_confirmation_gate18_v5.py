import ast
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import cat_confirmation_gate18_v5 as m
from experiments import bell_illumination_reference_gate15 as reference
from experiments import cat_confirmation_gate18_v5 as run
from experiments.train_cat_confirmation_gate18 import trainer_source as old_source
from infrastructure.signatures import SignatureError


@pytest.fixture(scope='module')
def frozen():
    path = m.ROOT / m.FREEZE
    sha = m.digest(path)
    return m.freeze(path, sha), sha


def test_continuation_changes_only_native_compatibility(frozen):
    f, _ = frozen
    old = m.diagnostic.original()
    assert set(f) - set(old) == {'compatibility_diffuse', 'completed_diagnostic', 'diagnostic_manifest'}
    for key in set(old) - {'protocol', 'sources', 'host_output', 'arms'}:
        assert f[key] == old[key], key
    for arm in m.ARMS:
        new = f['arms'][arm]
        assert new == dict(old['arms'][arm], protocol=m.PROTOCOL, trainer_sha256=new['trainer_sha256'])
        marker = "        coarse,reference=acquisition.compatibility_rgb(58,ix)"
        assert m.trainer_source(arm).split(marker)[1] == old_source(arm).split(marker)[1]
        ast.parse(m.trainer_source(arm), feature_version=(3, 8))
    m.ensure_inputs(f, m.paths(f))


def test_entrypoint_checks_new_freeze_and_archived_generation(frozen, tmp_path, monkeypatch):
    f, sha = frozen
    p = m.paths(f)
    auth = tmp_path / 'test-authorization.json'
    commit = '0' * 40
    m.write(auth, m.authorization(f, commit, sha))
    args = SimpleNamespace(phase='Final-Chart', commit=commit, freeze_sha256=sha, authorization=auth,
                           authorization_sha256=m.digest(auth),
                           reference_verification_sha256=f['reference_admission']['sha256'])
    monkeypatch.setattr(reference, 'validate_runtime', lambda paths: None)
    root = m.archived_root(p)
    statvfs = os.statvfs
    monkeypatch.setattr(os, 'statvfs', lambda path: SimpleNamespace(f_flag=os.ST_RDONLY)
                        if Path(path) == root else statvfs(path))

    class ReachedGeometry(Exception):
        pass

    def stop(self, setup, path):
        assert setup['reference_freeze_sha256'] == m.v4.V2_SHA
        assert self.freeze(m.ROOT / m.FREEZE, sha) == f
        with pytest.raises(SignatureError, match='Foreign Cat Gate 18 v5 freeze'):
            self.freeze(m.ROOT / m.v4.FREEZE, m.diagnostic.PARENT_SHA)
        raise ReachedGeometry

    monkeypatch.setattr(run.Acquisition, 'geometry', stop)
    with pytest.raises(ReachedGeometry):
        run.train_arm()(f, args, p)
    assert not args.output.exists()


@pytest.mark.parametrize('arm', m.ARMS)
def test_generated_compatibility_dispatch_changes_only_diffuse_and_restores_rng(frozen, arm):
    import torch

    @contextmanager
    def evaluation_scope(shader, torch_api, np_api):
        with torch.random.fork_rng(devices=[]):
            result = {'RNG_and_modes_restored': False}
            yield result
        result['RNG_and_modes_restored'] = True

    @contextmanager
    def fork_rng(devices):
        assert devices == [0]
        with torch.random.fork_rng(devices=[]):
            yield

    f, _ = frozen
    policy = f['compatibility_diffuse']
    pixels = np.array(policy['pixels'])
    rows = len(pixels)
    shape = (rows, policy['diffuse_samples'], 3)
    root = SimpleNamespace(f=f, diffuse_hashes=[])
    root.compatibility_diffuse = run.Acquisition.compatibility_diffuse.__get__(root)
    root.compatibility_witness = run.Acquisition.compatibility_witness.__get__(root)
    torch_api = SimpleNamespace(manual_seed=torch.random.default_generator.manual_seed, no_grad=torch.no_grad,
                                cuda=SimpleNamespace(manual_seed=torch.random.default_generator.manual_seed,
                                                     manual_seed_all=lambda seed: None),
                                random=SimpleNamespace(fork_rng=fork_rng))

    class Shader:
        cfg = {'random_azimuth': True}

        def __init__(self):
            self.spec, self.diffuse = [], []

        def sample_diffuse_directions(self, normals, is_train):
            return torch.rand(shape) if is_train else torch.zeros(shape)

        def shade_tensor(self, p, n, wo, q, u, kd, metallic, seed, is_train):
            assert not is_train
            spec = torch.rand((rows, 3), generator=torch.Generator().manual_seed(seed))
            return self.shade(n, spec)

        def shade_anisotropic_mixed(self, p, n, wo, mx, my, metal, kd, rot, raw, poses, is_train):
            assert not is_train
            return None, self.shade(n, torch.rand((rows, 3)))

        def shade(self, n, spec):
            self.spec.append(spec)
            self.diffuse.append(self.sample_diffuse_directions(n, False))
            return {'linear_rgb': spec}

    scalar = np.zeros((rows, 1), np.float32)
    first = dict(widths_major_minor=np.repeat(scalar, 2, axis=1),
                 metallic=scalar, color=np.repeat(scalar, 3, axis=1), pixel_indices=pixels)

    def evaluate(source):
        train = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == 'train')
        compat = next(node for node in ast.walk(train) if isinstance(node, ast.With) and any(
            isinstance(item.context_expr, ast.Call)
            and isinstance(item.context_expr.func, ast.Name) and item.context_expr.func.id == 'light_path'
            and item.context_expr.args and isinstance(item.context_expr.args[0], ast.Constant)
            and item.context_expr.args[0].value == 'compatibility' for item in node.items))
        witness = [node for node in ast.walk(train) if isinstance(node, ast.Assign)
                   and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                   and node.value.func.attr == 'compatibility_witness']
        shader = Shader()
        geometry = torch.zeros(rows, 3)
        report = {}
        bindings = dict(acquisition=root, shader=shader, torch=torch_api, np=np, tensor=torch.as_tensor,
                        evaluation_scope=evaluation_scope, native_tensor_default=lambda torch: nullcontext(),
                        light_path=lambda *args: nullcontext(), budget=lambda *args: None,
                        heterogeneous=True, tensor_plan=arm in m.TENSOR, first=first, ix=np.arange(rows),
                        p=geometry, n=geometry, wo=geometry, axis=geometry, rotation=geometry, captures=[],
                        tensor_math=SimpleNamespace(frame=lambda n: n, chart_q=lambda *args: None), report=report)
        before = torch.get_rng_state().clone()
        exec(compile(ast.Module(body=[compat, *witness], type_ignores=[]), 'test-cat-compatibility', 'exec'), bindings)
        assert torch.equal(before, torch.get_rng_state())
        assert 'sample_diffuse_directions' not in vars(shader)
        return shader, report

    original, _ = evaluate(old_source(arm))
    rotated, report = evaluate(m.trainer_source(arm))
    assert len(original.spec) == len(rotated.spec) == 32
    assert all(torch.equal(a, b) for a, b in zip(original.spec, rotated.spec))
    assert all(not torch.equal(a, b) for a, b in zip(original.diffuse, rotated.diffuse))
    witness = report['compatibility_diffuse']
    run.verify_witness(witness, policy)
    with pytest.raises(SignatureError, match='admission witness differs'):
        run.verify_witness(dict(witness, diffuse_direction_sha256=['0' * 64] * 32), policy)
