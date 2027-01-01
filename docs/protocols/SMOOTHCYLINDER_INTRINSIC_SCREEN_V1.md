# Smoothcylinder intrinsic normal-variation screen

Train one fresh T-A history with a temporary intrinsic surface-normal penalty. Use the authenticated original T-A history and shared-policy 50k mesh as the control. Preserve the single-view StableNormal and consensus admission failures. Consensus reduced matched cap p90 from 19.47° to 3.96° and passed all 12 steepest eligible views, but admitted only 5/10 shallow views against a requirement of seven. Keep that accuracy improvement as evidence for multiview priors under better support. [Consensus result](../results/anisotropic_geometry/smoothcylinder-normal-consensus-v1/RESULTS.md)

## Frozen intervention

The existing Geometry G curvature term takes a random tangent displacement and penalizes the angle to the shifted SDF normal. Its nominal epsilon is 1e-4, and its normalized angular computation uses a clamped arccos. The new diagnostic reuses the tangent-normal comparison and ordinary native SDF gradient machinery. Symmetric deterministic pairs, near-surface qualification and a saturating penalty address sampling parity, numerical conditioning near zero angle, and smoothing across sharp changes.

For each active 512-ray batch, take every eighth ray, rotating the offset by the absolute step modulo eight. Select the largest detached inner rendering-weight sample on that ray. Require detached inner mass ≥.10, absolute SDF ≤.020, and gradient norm ≥.10. Take a detached Newton recentering step using the native SDF and gradient. Build two orthonormal tangent directions using the gradient and least aligned coordinate axis. Query the SDF gradient at ±.005 scene units along each tangent. Each pair qualifies only if both query points are inside the renderer's unit domain, have absolute SDF ≤.005 and gradient norm ≥.10. This is a local approximation to following the zero level set, with observed SDF residuals used to limit off-surface comparisons.

For unit normals (n_+,n_-), set (d^2=\lVert n_+-n_-\rVert^2). Average the Geman–McClure penalty (d^2/(d^2+.10^2)) over qualified pairs, with a safe zero-support path. The roughly 5.7° chord scale is fixed before execution. The penalty is quadratic near zero and its influence decays at large normal differences. It can still smooth an edge whose sampled angular change lies in the quadratic range. Both query normals receive gradients through the SDF parameters. The selection, projection and tangent coordinates operate on detached tensors, so the extra term supplies no direct opacity or SDF-sign target. Positions, normals, geometry regions and validity derived from reference data, historical meshes, or an external model never enter training.

Use peak .001 at update index 1,000 and cosine decay to zero at 20,000. The peak uses the old curvature coefficient as a scale reference given the bounded penalty. The window follows the prepared early normal-guidance experiment. This is one fixed configuration. Record additional query counts, qualified pairs, outliers and raw loss every 250 active updates and at switch-off. Preserve T-A's 144-feature appearance, optimizer, seed 6033, original losses, data order and 300k scheduler horizon. Stop at 50k. Require the archived full and geometry initializers, the exact 1k fingerprint before activation, and the archived main-ray and CUDA RNG fingerprints through 50k. Report CPU RNG parity separately.

## Geometry and 50k decision

Reuse the same held axial depth, region definitions, SDF-based outward-normal qualification and both extraction policies. Score guided meshes at 5k, 15k, 30k and 50k. The historical T-A mesh is matched at 50k. Native camera-5 RGB PSNR/SSIM and previews are matched every 5k, while earlier extracted geometry is a treatment-only trajectory. The 15k and 30k meshes bracket switch-off. Report cap centroid elevation relative to z=.300, projected-area-weighted p95–p05 vertical spread, common and own held axial-depth and signed-normal errors, sidewall/rim preservation, missing/excess hits and silhouette IoU. Native validation supplies RGB reconstruction. There is no new held RGB or independent reference rendering.

A promising 50k result requires reductions greater than .005 in both absolute median cap elevation and vertical spread, and a common cap depth median reduction greater than the larger of 10% and .00012 scene units. Require projected cap area ≥.85 of nominal and at least six qualified cameras for the paired regional comparisons. Non-harm requires pooled IoU loss ≤.005, sidewall/rim common depth median increase ≤max(10%, .00012), common normal p95 increase ≤3°, region own-support recall loss ≤.02, and camera-5 PSNR loss ≤1 dB. The inherited cap harm clauses also apply when cap depth, elevation or spread worsen beyond their margins. Indeterminate support or smaller changes yield an inconclusive result unless a harm criterion resolves the outcome. No automatic extension.

## Bounded execution

One 50,000-update history, 25.6M main rays, 4.096B main sample slots and ten validation calls. The 19k active updates schedule at most 1,216,000 anchors and 4,864,000 extra SDF-forward and gradient points. The objective adds one term to the native backward, with no extra backward probes. Retain five fresh owned CPU checkpoint reads, one at 1k and one each at 5k, 15k, 30k and 50k, four 512³ grids and 58,320,000 offline held candidate-ray slots. No historical checkpoint reads, reference integrations, new inference, extra histories or retries. Use the accepted A100 GPU 0, four CPUs, 128 GiB without swap, 75% CUDA allocator limit and existing phase storage limits. Host watchdog 32,400 s, training 21,600 s, pairing 600 s, extraction and verification 3,600 s each, with 30 s kill grace. Expected runtime is roughly two hours based on the original T-A history. The GPU cost of the new derivative remains unmeasured.

CPU validation covered the exact plane, symmetric tangent pairs on a sphere, large-angle attenuation, finite-difference parameter derivatives on a curved height field, no weight adjoint, actual pinned renderer edits, training and scoring bindings, and launcher isolation. Sixteen focused and inherited tests passed. The isolated worker also passed the plane and finite-difference fixtures in pinned Python 3.8.10 and PyTorch 1.8.1 with CUDA unavailable. No training, inference or checkpoint reading occurred in preparation.

- Protocol `smoothcylinder-intrinsic-screen-v1`
- Freeze `docs/protocols/SMOOTHCYLINDER_INTRINSIC_SCREEN_V1.freeze.json`
- Output `/home/isavand/paper/evidence/smoothcylinder-intrinsic-screen-v1-537e2d6b8e89468086c6c223a38c75aa`
- Launcher `experiments/run_smoothcylinder_intrinsic.sh`

After exact approval, generate authorization in the clean checkout and invoke the launcher with the persistent tmux server available.

```bash
export SMOOTHCYLINDER_INTRINSIC_AUTH=/home/isavand/paper/evidence/smoothcylinder-intrinsic-screen-v1-authorization.json
/home/isavand/farima/bin/python3 -B - <<'PY'
import os
import subprocess
from pathlib import Path
from experiments import run_smoothcylinder_intrinsic as p

freeze = p.ROOT / p.FREEZE
digest = p.g.digest(freeze)
commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
p.g.write(Path(os.environ['SMOOTHCYLINDER_INTRINSIC_AUTH']),
          p.authorization(p.load_plan(digest), commit, digest))
PY
bash experiments/run_smoothcylinder_intrinsic.sh
```
