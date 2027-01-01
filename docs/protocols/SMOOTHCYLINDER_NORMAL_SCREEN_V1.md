# Smoothcylinder orientation-only StableNormal screen

The existing T-A result remains the practical geometry control. Its 50k cap has +.02826 scene-unit median interior uplift and +.05367 central uplift, despite stronger sidewall and rim geometry than N-A. The Sphere uniform-width result remains a negative material ablation, with D9 and B-K retained. [Smoothcylinder transfer](../results/anisotropic_geometry/smoothcylinder-native-transfer-complete/RESULTS.md) · [Sphere uniform-width result](../results/anisotropic_geometry/stage2-identifiability-v3/uniform-width-v1/RESULTS.md)

## Fitting-view reliability gate

Run the validated full StableNormal pipeline on all 89 existing fitting RGB images at native 1080×1080, using the accepted 768 processing edge, ten steps, one FP16 ensemble and isolated seed 6033 plus camera ID. Reuse the Gate 36 V2 weights, runtime and RNG scope, and the Gate 37 V4 full-model coordinate convention. Convert model normals by negating their three components into optical coordinates and applying the calibrated camera-to-world rotation. Preserve the raw vectors and validity masks. Use no validation or held image as an inference target.

Score the predictions offline against the authenticated, guarded axial-depth normals in fitting views. Count valid predictions and camera-facing usable predictions separately, and report signed per-view medians, p90/p95 and coverage in the cap, sidewall and rim. The training-facing filter requires a dot product of at least .20 against the viewing direction. In each of the cap and sidewall regions, require at least 12 views with at least 1,024 qualified depth-derived normals. At least 80% of those views must meet 90% usable coverage and signed-angle median/p90 at most 20°/40° for the cap and 25°/45° for the sidewall. The rim is a reported diagnostic. These thresholds are frozen before predictions. Missing or poor cap predictions stop the batch after saving the full inventory and evaluation. Sample contact-sheet cameras are fixed by the fitting index.

File-only preparation found 74 fitting views meeting the cap support count (9,912,234 qualified reference normals over all fitting views), and 70 meeting the sidewall count (8,750,374 over all views). This establishes reference support for the gate. StableNormal accuracy on Smoothcylinder remains unmeasured.

## Guided T-A

If admitted, pack model-coordinate normals and validity only, in the authenticated 89-camera row-major ordering. The isolated geometry worker sees the original fitting and validation RGB/calibration, the prediction-only target mount, the frozen appearance assets and the existing native code and JIT cache. No reference depth, region, mask, cap plane, held RGB or historical checkpoint is in that mount. The training loss uses all qualified rays, including sidewall and rim, without using reference regions.

Keep the original V2 144-feature appearance, seed 6033, native data order, losses, optimizer and 300k learning-rate horizon. Match the authenticated full initializer and shared geometry initializer and require an exact match to the historical 1k network fingerprint before intervention. Stop the unmodified native loop at 50k using the persisted optimizer and training lifecycle. Training verification compares the historical main ray and CUDA RNG ledgers across all 50k updates and reports CPU RNG parity separately.

Reuse Gate 37's .005 peak, [1000,20000) window and cosine decay to zero. Aggregate unit SDF normals from inner samples using the **detached** native rendering weights. Apply a signed cosine loss to the direction of the resulting moment. A prediction must be valid and camera-facing, the detached inner-sample mass must be at least .10, and the detached moment norm must be at least 20% of that mass. Average over eligible rays with a safe zero-support path. This design sends gradients through the SDF normals without a direct gradient through opacity, sample weights, eligibility or their normalization. Geometry changes can still alter opacity indirectly. Store coverage and loss diagnostics every 250 active updates and at the end of the window. Preserve native validation every 5k and numeric geometry at 5k, 15k, 30k and 50k. The original T-A control has matched native previews and RGB validation throughout this interval and an authenticated shared-policy 50k mesh. Its early previews are volumetric diagnostics. The new early meshes measure the guided trajectory, and early between-arm extracted-surface differences remain undefined.

## Evaluation and prospective decision

Score the four guided shared-policy meshes and the archived T-A 50k control against the original ten held depth maps. For 50k report own and common support, signed and absolute axial error, signed-normal error, full silhouette IoU, misses and excess hits, and cap/sidewall/rim metrics. Qualify normals using the existing SDF sign convention. Preserve native camera-5 RGB PSNR and SSIM trajectories. No additional held RGB rendering enters this screen.

Measure signed interior cap elevation relative to z=.300 with the established projected triangle-area convention, and measure vertical spread as p95 minus p05. Compare 50k endpoints for control selection. A promising result requires more than .005 reduction in absolute median cap elevation and in cap spread, plus common cap depth median improvement greater than the larger of 10% of control error and .00012. Require at least .85 of nominal projected cap area in both meshes and at least six qualified cameras for the compared depth and normal summaries. The held IoU may decline by at most .005. Sidewall and rim common depth medians may increase by at most the larger of 10% and .00012, and their common normal p95 may increase by at most 3°. Exceeding these harm limits, or worsening cap elevation or spread by more than .005, is harmful. Other outcomes are inconclusive. Report normal improvement, cap height and photometry independently. The result qualifies a potential separately authorized longer study only if promising. No automatic continuation beyond 50k.

## Execution envelope and readiness

The persistent launcher runs prediction, file-only admission, conditional native training, control pairing, extraction and CPU reporting. Maximum 89 new StableNormal forwards, 50,000 optimizer updates, 25.6 million training rays, 4.096 billion final training sample slots, ten native validation calls and five fresh owned CPU checkpoint reads (1k roundtrip and four extraction reads). Allow four 512³ grids, both established extraction policies, and 58,320,000 CPU held candidate-ray slots. Zero historical checkpoint reads, additional histories, retries or new photometric references. Prediction plus normal-target output is capped at 5 GiB. Use one A100 GPU 0 and four CPUs. Keep the native 128 GiB RAM and no-swap envelope, 16 GiB phase cap, 75% native CUDA allocator and 40% StableNormal allocator. Watchdogs allow 4,800 seconds for prediction, 1,800 for CPU admission, 21,600 for training, 600 for pairing, 3,600 each for extraction and CPU scoring, and 36,000 overall with 30 s kill grace. Expected total is roughly two hours if admitted, based on archived T-A runtime. The optimizer and appearance stages are unchanged.

Focused CPU checks cover the actual generated training and renderer functions, entered and unwound checkpoint guards, an orientation gradient with no opacity adjoint, authenticated intrinsics and pixel indexing, the reliability rule and the generated mount order. Verified the restricted worker in pinned Python 3.8.10 and Torch 1.8.1+cu111 with CUDA unavailable. The actual full StableNormal, YOSO, scheduler, DINO and custom classes imported in the pinned prediction interpreter with CUDA hidden. No inference, optimization, checkpoint deserialization or scientific rendering occurred in preparation.

- Protocol `smoothcylinder-normal-screen-v1`
- Freeze `docs/protocols/SMOOTHCYLINDER_NORMAL_SCREEN_V1.freeze.json`
- Output `/home/isavand/paper/evidence/smoothcylinder-normal-screen-v1-d7aa89790785459d868043e7632109d`
- Launcher `experiments/run_smoothcylinder_normal.sh`

After approval of the exact commit and freeze, generate the authorization in the clean checkout and invoke the tracked launcher from a shell connected to the independently persistent tmux server.

```bash
export SMOOTHCYLINDER_NORMAL_AUTH=/home/isavand/paper/evidence/smoothcylinder-normal-screen-v1-authorization.json
/home/isavand/farima/bin/python3 -B - <<'PY'
import os
import subprocess
from pathlib import Path
from experiments import run_smoothcylinder_normal as p

freeze = p.ROOT / p.FREEZE
digest = p.g.digest(freeze)
commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
p.g.write(Path(os.environ['SMOOTHCYLINDER_NORMAL_AUTH']),
          p.authorization(p.load_plan(digest), commit, digest))
PY
bash experiments/run_smoothcylinder_normal.sh
```
