# Gate 37 V4 · Cat convention witness RGB correction

**FIX AND PROCEED with one prediction-only batch after exact approval.** V3 initialized StableNormal, ran the two Cat cases and failed the frozen convention gate. The original PNGs, predictions, receipt and consumed authorization remain preserved. The failed inputs were white silhouettes because the caller clipped and rescaled bytes that the encoder had already quantized. [V3 execution and file-only diagnosis](../results/publication_gate37/failed-cat-witness-v3/RESULTS.md)

## Corrected inputs and validation

`cat_input()` now passes the existing `linear_to_srgb` byte output directly to the RGB image. The archived RGB, reference normals, calibration, 128² raster and black background remain as specified. Both approved PNGs are bound by SHA-256 in the freeze and authorization. CPU preflight recomputes the encoding from the archived linear reference and compares every pixel to the frozen PNG. The GPU path verifies the same binding, supplies those RGB pixels and preserves a byte-exact copy of the PNG in the witness output. A later target-seal replay also requires the executed PNG identities.

| Cat view | Foreground pixels | Distinct foreground RGB triplets | Foreground minima R/G/B | Foreground maxima R/G/B |
| --- | ---: | ---: | --- | --- |
| 0 | 5,033 | 1,341 | 5 / 8 / 4 | 86 / 100 / 89 |
| 58 | 4,861 | 1,281 | 12 / 16 / 8 | 86 / 100 / 85 |

The corrected 128 × 128 × 3 uint8 arrays agree exactly with the once-encoded archive. Every background pixel is black. The four focused CPU tests include a regression that substitutes the V3 double-quantized pixels and verifies that the actual preflight stops before model imports. [Cat 0 RGB](../results/publication_gate37/cat-rgb-validation-v4/convention-cat-0-rgb.png) · [Cat 58 RGB](../results/publication_gate37/cat-rgb-validation-v4/convention-cat-58-rgb.png) · [Validation and input identities](../results/publication_gate37/cat-rgb-validation-v4/validation.json)

The CPU probe used the pinned interpreter, Gate 36 V2 image adapter and the upstream StableNormal call with a stand-in that stops at the entry to latent encoding. It checked the actual canonical uint8-to-FP16 conversion and the upstream antialiased resize in CPU FP32. The pinned CPU resize kernel does not support FP16. Production GPU precision stays frozen. The two Cat cases reach 768 × 768 with normalized values in [−1,1], and authenticated Bear camera 21 follows the same path from height 1024, width 768 to height 768, width 576. Inspection confirmed that the prepared input passes to YOSO with its preprocessing skipped, while the pinned DINO branch receives the normalized tensor. The final adapter checks the original image shape and preserves model-coordinate vectors and validity through row-major packing. No further range, raster or coordinate correction was identified. [V2 raster validation](../results/publication_gate37/raster-v2-validation/validation.json) · [V3 dependency validation](../results/publication_gate37/import-validation-v3/validation.json)

## Execution proposal

V4 retains both Cat cameras, the original fixed signs, two-pixel-eroded support, 35° per-view median limit and 65% axis sign agreement minimum. The same two calls gate the remaining 76 Bear forwards. The ten authenticated Bear reuse inputs and matched 50k design remain bound, including the .005 coefficient and active interval [1000,20000). The accepted model, inference settings, numeric thresholds and work limits carry forward. Geometry requires a separate authorization with the eventual admitted target seal. [Original scientific definitions](BEAR_NORMAL_GUIDANCE_GATE37_V1.md)

| Item | Exact identity or bound |
| --- | --- |
| Protocol and phase | `bear-normal-guidance-gate37-v4`, `predictions` |
| Source | Clean published commit containing this freeze, directly descended from `be75ad36ad04b31cd00d1fe4b6e7c7f23019e0ea` |
| Freeze | `docs/protocols/BEAR_NORMAL_GUIDANCE_GATE37_V4.freeze.json` |
| Freeze SHA-256 | `aeec5099e93133f0df87d530eba33fdfe24cc6db7b14513af322400825ee5a04` |
| Fresh prediction output | `/home/isavand/paper/evidence/bear-normal-gate37-targets-v4-72340a1bcb544d1db758d3324d804354` |
| Resource ceiling | One A100 GPU 0, .40 allocator fraction, four CPUs, 3 GiB outputs, 3,600 s watchdog and 30 s kill grace |
| Work ceiling | Two Cat forwards and at most 76 conditional Bear forwards. Zero retries, optimization, historical checkpoint loads and independent reference renders |

After approval, create the exact one-launch authorization and use the tracked launcher in a persistent tmux pane. A mismatched Cat PNG stops preflight before GPU startup. A failed convention check stops the batch after the two Cat calls and preserves the raw outputs.

```bash
export BEAR_GATE37_COMMIT='<approved full commit>'
export BEAR_GATE37_FREEZE_SHA256=aeec5099e93133f0df87d530eba33fdfe24cc6db7b14513af322400825ee5a04
export BEAR_GATE37_TARGET_AUTH='/home/isavand/paper/evidence/bear-normal-gate37-targets-v4-72340a1bcb544d1db758d3324d804354-authorization.json'
test "$(git rev-parse HEAD)" = "$BEAR_GATE37_COMMIT"
/home/isavand/farima/bin/python3 -B - <<'PY'
import os
from benchmarks.bell_nero_gate29 import write
from experiments.bear_normal_gate37 import authorization, plan

env = os.environ
sha = env["BEAR_GATE37_FREEZE_SHA256"]
write(env["BEAR_GATE37_TARGET_AUTH"], authorization(plan(sha), env["BEAR_GATE37_COMMIT"], sha, "predictions"))
PY
bash experiments/run_bear_normal_gate37_targets.sh
```

The full-model convention remains pending the corrected witness. Preparation completed no inference, model weight loads, training or reference rendering.
