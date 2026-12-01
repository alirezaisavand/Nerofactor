"""File-only replay of the failed Cat native compatibility check."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import cat_confirmation_gate18_v4 as m
from benchmarks.neural_observation_e16 import POLICY, compatibility


def audit():
    commit = '716b5914847f565280c5a96c18469a46140aa550'
    sha = '0275e289dd333f75660954b207078cba1fcbcb011119c1ec97434a4a384c20ae'
    auth_sha = 'df9fc9084e94870f3cfc8fa9201c09330b1976c27b1d959a773e7ba6da02c2c2'
    f = m.freeze(m.ROOT / m.FREEZE, sha)
    p = m.paths(f)
    m.ensure_inputs(f, p)
    batch = Path(f['host_output'])
    arm = m.TENSOR[0]
    run = batch / arm
    m.require(m.digest(batch / 'freeze.json') == sha
              and m.digest(batch / 'authorization.json') == auth_sha
              and m.read(batch / 'authorization.json') == m.authorization(f, commit, sha)
              and (batch / 'image-id.txt').read_text().strip() == f['image'],
              'Unexpected Cat v4 batch identity')
    m.require((batch / f'{arm}-exit-code.txt').read_text().strip() == '1'
              and (batch / f'{arm}-container-absent.txt').read_text().strip() == 'absent'
              and not any((batch / phase).exists() or (batch / f'{phase}.cid').exists()
                          for phase in f['phases'][1:]), 'Unexpected Cat v4 phase evidence')
    failed = m.read(run / 'recovery.json')
    cap = run / 'native-reference-gate.npz'
    z = m.numeric(cap)
    m.require(failed['protocol'] == m.PROTOCOL and failed['commit'] == commit
              and failed['freeze_sha256'] == sha and failed['authorization_sha256'] == auth_sha
              and failed['arm'] == arm and failed['status'] == 'failed'
              and failed['optimizer_returns'] == 0 and failed['saved_endpoints'] == []
              and failed['historical_arm_initial_parity_verified']
              and failed['counters']['shader_calls'] == 32
              and failed['counters']['shadow_rays'] == 32 * 24 * 1536
              and failed['error'].endswith('Native/reference compatibility or precision gate failed before optimization'),
              'Unexpected Cat v4 training receipt')
    admitted = m.read(m.check(m.ROOT / m.ADMISSION, f['reference_admission']))
    root = m.archived_root(p)
    receipt = m.read(m.check(root / 'receipt.json', admitted['reference_receipt']))
    camera, = m.SPLITS['validation']
    view = m.numeric(m.check(root / f'view-{camera}.npz', receipt['outputs'][f'view-{camera}.npz']))
    ix = np.linspace(0, len(view['pixel_indices']) - 1, 24).astype(int)
    np.testing.assert_array_equal(z['pixel_indices'], view['pixel_indices'][ix])
    np.testing.assert_array_equal(np.stack([z['coarse'], z['reference']]), view['components'][:, ix, 0, 2])
    policy = f['policy']
    absolute, relative = (policy['compatibility_' + k] for k in ('absolute', 'relative'))
    g = abs(z['reference'] - z['coarse'])
    replay = compatibility(z['native_draws'], z['reference'], g, absolute, relative)
    for key, value in replay.items():
        np.testing.assert_allclose(value, failed['native_reference_gate'][key], rtol=2e-12, atol=1e-15)
    values = z['native_draws'].astype(np.float64)
    delta = values.mean(0) - z['reference']
    se = values.std(0, ddof=1) / np.sqrt(len(values))
    allowance = POLICY['compatibility_SE_multiplier'] * se + g + POLICY['float32_guard']
    failures = abs(delta) > absolute + allowance
    m.require(failures.sum() == replay['component_failures'] == 2
              and replay['precision_adequate'] and replay['pooled_difference'] <= replay['pooled_limit'],
              'Different Cat native gate failure')
    violations = []
    for i in np.flatnonzero(failures.any(axis=1)):
        row = ix[i]
        pixel = int(z['pixel_indices'][i])
        components = view['components'][:, row, 0]
        violations.append(dict(pixel=pixel, row_column=divmod(pixel, m.SIZE),
            channels=[c for c, bad in zip('RGB', failures[i]) if bad],
            native_RGB_mean=values[:, i].mean(axis=0).tolist(), signed_RGB_delta=delta[i].tolist(),
            empirical_SE=se[i].tolist(), original_RGB_limits=(absolute + allowance[i]).tolist(),
            reference_components_coarse_fine=components.tolist(),
            reference_diffuse_fraction=(components[1, 0] / components[1, 2]).tolist(),
            normal_dot_view=float(view['normals'][row] @ view['outgoing'][row]),
            widths_major_minor=view['widths_major_minor'][row].tolist()))
    files = ['freeze.json', 'authorization.json', 'image-id.txt', f'{arm}-exit-code.txt',
             f'{arm}-container-absent.txt', f'{arm}-console.txt', f'{arm}.cid',
             f'{arm}/initial.json', f'{arm}/progress.json', f'{arm}/recovery.json', f'{arm}/{cap.name}']
    return dict(source_output=str(batch), commit=commit, freeze_sha256=sha, reference=admitted['reference_receipt'],
                artifacts={k: m.item(batch / k) for k in files}, camera=camera, pixels=z['pixel_indices'].tolist(),
                optimizer_returns=0, stages_started=[arm], native_gate=replay, violations=violations,
                output_components='Saved native totals only. Reference stores diffuse, specular and total.',
                native_receipt_cleanup_verified=failed['cleanup_verified'], host_container_absent=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    m.write(args.output, audit())
