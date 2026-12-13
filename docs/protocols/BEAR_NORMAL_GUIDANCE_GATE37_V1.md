# Gate 37 · Temporary StableNormal guidance for Bear NeuS

**Ready for the convention and fitting-target batch after explicit approval. Geometry training is conditional on an admitted independent full-model convention witness and a separate exact execution authorization.**

Gate 36 found a consistent deficiency in the A and D tray-wall normals and complementary evidence from StableNormal. At 72,350 shared Bear wall pixels the medians were 77.15° for A, 76.70° for D and 15.11° for StableNormal. The prior's median wall error was lower in every fitting view. Its body median was 15.53° against 3.67° and 3.15°, and its pooled tray-floor median also trailed both meshes. Cross-view disagreement was 18.83° median and 69.61° p95 on 2,014 scored anchors. A directional cue can improve a local orientation estimate without determining tray recess, and the predicted field can carry reflection-associated defects. This screen retains curvature and tests one limited-duration auxiliary prior. [Gate 36 measurements and visual panels](../results/publication_gate36/complete-v2/RESULTS.md)

## Coordinate admission

The pinned full decoder exposes the decoded channels directly after resizing and normalization. The public evaluation decodes both PNGs and compares channel-aligned normals, with no physical reference-axis definition at that boundary. The maintainer gives left/up and left-handed axes while referring to DSINE, which describes a right-handed convention. The pinned FastForks Turbo implementation supports the three-axis negation for the shared YOSO initializer. This evidence motivates the frozen conversion and leaves the refinement network independently unconfirmed. The recorded Gate 36 angles remain provisional. [Pinned full decoder](https://github.com/Stable-X/StableNormal/blob/594b934630ab3bc71f35c77d14ec7feb98480cd0/stablenormal/pipeline_stablenormal.py#L660-L684) · [Pinned metric code](https://github.com/Stable-X/StableNormal/blob/594b934630ab3bc71f35c77d14ec7feb98480cd0/stablenormal/metrics/compute_metric.py#L112-L142) · [Maintainer note](https://github.com/Stable-X/StableNormal/issues/18) · [DSINE convention](https://github.com/baegwangbin/DSINE#about-the-coordinate-system) · [Independent Turbo conversion](https://github.com/kleinicke/fastforks/blob/0d6d8b0a45648665f2cb63c26e6ec2737ec8403a/src/fastforks/depth/models/stablenormal/model.py#L10-L12)

Use the already calibrated Cat reference for a two-forward full-model check, independent of Bear and Bell. Cameras 0 and 58 have saved ray normals, calibration and complete admitted directional-reference RGB on the benchmark-defined Cat mesh. Encode the existing fine linear target to exact sRGB by the standard transfer and nearest uint8 rounding, with black at mesh misses. No new reference integration or camera decoding is required. A CPU check confirmed the saved rays reproduce from calibration and the two inputs contain zero clipped highlight pixels. The two-pixel-eroded masks contain 4,140 and 4,004 reference points. The expected +X, −X, +Y, −Y and viewer-facing −Z cohorts have 412, 1,064, 1,073, 2,354 and 7,093 points respectively at absolute axis component ≥ .5. Cohorts can overlap. [Admitted Cat reference](../results/publication_gate18/reference-admission-v1/admission.json)

Apply only the declared model-to-optical negation, then compare to the projected outward reference normals. Require complete valid output on the eroded support, median signed error ≤35° in each camera, and at least 65% sign agreement on each pooled axis cohort with at least 50 points. The fixed test rejects a reversed axis or an inconclusive predictor. A failure stops after two calls with the raw vectors and witness evidence saved. A pass admits the fixed mapping for this screen and only then permits the 76 missing Bear predictions. No alternate signs are selected. The synthetic Cat check may be inconclusive because of prediction errors and 128² acquisition detail.

## Matched 50k geometry screen

| Item | Frozen choice |
| --- | --- |
| G0 | Gate 34 A, original inner stability normalization and the reviewed fitting masks |
| G1 | Same recipe plus the foreground-rendered normal objective |
| Acquisition | Gate 31 admitted Bear RGB, 86 fitting, validation camera 49 and the original held split |
| Optimization | Seed 6033, authenticated fresh initialization, original Adam and 300k learning-rate horizon, stop at 50k |
| Prefix | Both arms must replay the same archived numeric 1k witnesses and network fingerprint, using their own fresh 1k CPU checkpoint roundtrip |
| Checkpoints | Preserve 1k, 15k, 30k and 50k. Only the owned 1k and 50k checkpoints are read per arm |
| Schedules | Gate 34 A mask starts at .1, joins the original schedule at 1k, and retains the original stability coefficient 3, curvature, Eikonal, RGB, opacity and occlusion settings |
| Extraction | One domain-aware 512³ endpoint per arm, exact float32 cleanup and original raw-SDF consistency gate |

The 50k run stays before the established first ray-pool wrap. Both arms use the same native initial permutation, with no new random draws in the supervision path. The SDF proposal distributions can diverge with the geometry. The prior uses the actual pre-shuffle slice and recovers its original half-pixel centers from calibrated camera-space directions. Guides are indexed by their fitting camera and original raster, then rotated to world coordinates with the same training pose. G0 has no guide mount. Both arms see the original admitted training and validation inputs, while the scan and held data enter only the host evaluator. [Gate 34 A scientific provenance](../results/publication_gate34/complete-v3/RESULTS.md)

### Normal objective and supervision support

For each ray, let `w_j` be the native foreground-only NeuS weights, `a = clamp(sum_j w_j, 0, 1)`, and `m = sum_j w_j g_j/max(||g_j||, 1e-4)`, where `g_j` is the differentiable spatial SDF gradient at an inner-region midpoint. Outside samples contribute zero. Define `d = (m · target)/sqrt(||m||² + (.05 a)² + 1e-12)` and use the per-ray penalty `1 − a ((1 + clamp(d,−1,1))/2)²`. Average over sampled rays that have a valid prior and lie inside the admitted fitting foreground mask, with a safe denominator of one for an empty eligible set. This signed angular surrogate distinguishes alignment from opposition, reduces the influence of opposed outliers, and damps an undefined direction when the moment is weak or cancelling. Zero eligible rays give zero loss and gradient. Zero opacity gives maximal penalty on eligible rays. Low opacity cannot remove a ray from the denominator. Both the SDF-gradient graph and foreground-weight graph remain live, including the weight path through opacity and transmittance. This is a joint orientation-and-support intervention on the existing fitting foreground. An observed effect cannot be assigned exclusively to rotation or opacity.

Use one fixed mask-and-validity rule. The sealed StableNormal exports cover full RGB rasters, and validity flags are numerical. A stricter current-geometry or multiview eligibility rule can discard the absent-wall directions the experiment is designed to test. The initial screen therefore uses the robust temporary prior throughout the valid fitting foreground, including body pixels, with no scan region, normal reference, learned confidence model or held-view tuning. Compare body and tray outcomes explicitly.

Use a peak coefficient .005 at iteration 1,000 and cosine decay to zero before iteration 20,000. The first 1,000 updates and the final 30,000 updates have zero added weight. The bounded raw penalty limits the additive scalar contribution to .005. As scale context, the archived Gate 34 A late-prefix probe has weighted SDF gradient norms .759 RGB, .167 Eikonal, .512 foreground mask, .576 background mask and .00116 opacity, with weighted curvature about 1.49e-7. The angular term may be stronger than curvature locally despite a small coefficient. A scalar loss cap does not cap the full parameter gradient through the SDF. The actual weighted SDF norms and signed cosines against RGB, Eikonal, mask, curvature, opacity and occlusion are recorded at the frozen probe iterations on the existing forward graph. Coverage, low opacity, small moments and the measured loss are recorded every 250 active updates and at active probe steps. No tuning follows from these logs within the screen. [Archived A prefix probes](../results/publication_gate34/complete-v3/original-train-receipt.json)

## Evaluation and decision

The primary comparison is G1 versus G0 at 50k. Report silhouette IoU, recall, precision and missing/excess pixels, plus held own-support and pairwise-common scan depth and signed-normal errors for the original regions. Use the established scan-frame profiles for signed recess, wall inclination, floor relief and ridge structure. Report symmetric surface distances and F-scores, topology, signed SDF consistency, validation trajectories, elapsed time and peak memory. The original Gate 31 capture supplies context only and does not restrict the primary pairwise support. Gate 34/35 at 150k and Gate 31 at 300k are historical context. The extraction phase omits the legacy fitting-view receiving casts and material handoff, since the experiment ends with geometry evaluation.

An improvement requires orientation evidence on the held tray together with more accurate recess or relief, without hiding loss of support or new body tails. Separately report an angular improvement with unchanged depth or topology. Keep curvature removal, mask replacement, confidence alternatives and independent anisotropic-object confirmation for later decisions. A 50k screening outcome does not establish final 300k performance.

## Execution proposal

| Item | Exact identity or bound |
| --- | --- |
| Protocol | `bear-normal-guidance-gate37-v1` |
| Source | The clean committed Gate 37 preparation descended from `548f34a11c0fbcd4893f466625e3aa7e03453075` |
| Freeze | `docs/protocols/BEAR_NORMAL_GUIDANCE_GATE37_V1.freeze.json` |
| Freeze SHA-256 | `238219dea3943d63a4a0ca6b6181f657ad3bcd1c612764c16d1ba7fb6fe86648` |
| Fresh target output | `/home/isavand/paper/evidence/bear-normal-gate37-targets-v1-b3ab106d6d67420ba06b1c4635ce18fa` |
| Fresh geometry output | `/home/isavand/paper/evidence/bear-normal-gate37-50k-v1-a559fa25d4d14d2a95faf3d7df9ce254` |
| Target workload | 2 Cat witnesses then at most 76 Bear forwards, 10 exact reused Bear exports, zero held/validation forwards. A100 GPU 0 and .40 allocator fraction, staged Gate 36 FP16 model, 768 processing edge, ten refinement steps, ensemble one, scoped CPU/CUDA and explicit RNG streams at `6033 + camera_id` |
| Target limits | 3,600 s and 30 s kill grace, four CPU threads, 3 GiB output cap. Archived Bear latency implies roughly 65 s of timed forward work with model load, decode, packing and disk writing measured separately. The 86 fitting guides pack to 1,082,130,432 raw bytes plus header |
| Geometry workload per arm | 50,000 updates at 512 rays, 25,600,000 training rays and 4,096,000,000 final sample slots. 50 validation calls, 2,457,600 validation rays. In G1 the prior consumes at most 9,728,000 of the existing rays and 1,556,480,000 existing sample slots |
| Diagnostic work | Archived first-1k prefix work per arm. At most 49 additional same-graph component reverse sweeps per arm across seven fixed iterations. No extra supervised renderer forwards |
| Extraction and offline work | 2 × 512³ grids, up to 512 gradient and 1,536 SDF witness points per mesh, 3,932,160 held rays, 71,688 tray profile rays and 1,000,000 bidirectional distance queries |
| Geometry runtime | Accepted image `sha256:40024bfedce45251e359d6af63f26bf5a497136d2916d8b06046cc09b5f45331`, GPU 0, .75 allocator fraction, 4 CPUs, 128 GiB RAM without swap, 256 PIDs, 4 GiB shared memory and 16 GiB output per native phase |
| Geometry watchdogs | Per arm 24,000 s train and 14,400 s extract with inherited inner 60 s margin. 7,200 s file-only verification, 90,000 s batch, 30 s kill grace. The Gate 34 A 150k wall time projects to about 2.15 h at 50k before supervision overhead |
| Excluded work | Zero historical checkpoint loads, material updates, independent reference renders, extra arms or retries |

First authorize the clean commit, exact freeze and target output. The `predictions` authorization covers only the two Cat cases and the conditional remaining 76 Bear images. The staged GPU launcher uses the original numeric prediction adapter. It writes the passed convention and a seal binding all new images and reused exports. Then authorize geometry by binding the target-seal SHA-256 and fresh geometry output. The host checks the seal, original prediction authorization and saved Cat witness, then mounts only the packed fitting targets and their manifest for the guided worker. The persistent geometry launcher runs G0 training and extraction, G1 training and extraction, then verification. Any mandatory failure stops without retry.

After the respective approvals, generate the exact authorization from a clean checkout in a persistent tmux pane. For target execution, set `BEAR_GATE37_MODE=predictions` and `BEAR_GATE37_AUTH` to a fresh authorization JSON path, then run the following. For the geometry execution, set `BEAR_GATE37_MODE=geometry` and supply the separately approved `BEAR_GATE37_TARGET_SEAL` SHA-256 with a distinct authorization path.

```bash
export BEAR_GATE37_COMMIT="$(git rev-parse HEAD)"
export BEAR_GATE37_FREEZE_SHA256=238219dea3943d63a4a0ca6b6181f657ad3bcd1c612764c16d1ba7fb6fe86648
/home/isavand/farima/bin/python3 -B - <<'PY'
import os
from benchmarks.bell_nero_gate29 import write
from experiments.bear_normal_gate37 import authorization, plan

env = os.environ
sha = env["BEAR_GATE37_FREEZE_SHA256"]
write(env["BEAR_GATE37_AUTH"], authorization(plan(sha), env["BEAR_GATE37_COMMIT"], sha,
      env["BEAR_GATE37_MODE"], env.get("BEAR_GATE37_TARGET_SEAL")))
PY
if [[ "$BEAR_GATE37_MODE" == predictions ]]; then
    BEAR_GATE37_TARGET_AUTH="$BEAR_GATE37_AUTH" bash experiments/run_bear_normal_gate37_targets.sh
else
    BEAR_GATE37_GEOMETRY_AUTH="$BEAR_GATE37_AUTH" bash experiments/run_bear_normal_gate37.sh
fi
```

Validation covered the live generated render body and its mixed derivative, autograd finite differences, signed and invalid targets, zero-support and low-opacity handling, rotated calibration and pixel mapping, both generated trainer binding arms and cleanup, the fixed convention gate on synthetic signed controls built from the exact Cat reference arrays, and the staged 300k-horizon/50k-stop plan. Eight focused CPU tests and fourteen inherited screening tests passed. The 22-case check used no GPU, model inference, checkpoint deserialization or scientific rendering.
