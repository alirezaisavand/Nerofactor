# Gate 13 v2 — timeout, preserved prefix and partial diagnostics

**BLOCKED.** Neither the fixed 10k comparison nor geometry-induced material
compensation can be evaluated. K1-Oracle reached **6,210 original Adam returns**
before the **8,940-second inner watchdog** terminated it (exit 124/SIGTERM).
K1-O1 was never started. There was no resume, retry, horizon extension, scientific
source modification, relighting or segmentation execution.
The exception's word “Geometry” comes from the reused signal handler; this was
the material runner, not a geometry-training launch.

Native commit: `1189a8b9077830f93d331e076250bd985ca67cfa`.
Freeze: `3a91ed2ef74e013dc579789a54d95a44f45623d0912868ee353f484d9627e64e`.
Authorization: `6693178ca48fecc31f6be7e4eda58151f6e0e0c2893dc4b6133f8837f8973b3c`.

The original batch is unchanged:
`/home/isavand/paper/evidence/bell-material-gate13-v2-26c321ef06d54147a552009db92801ae`.
Separate file-only diagnostics are at the sibling `...-partial-analysis-v2`;
the first strict-replay failure remains at `...-partial-analysis-v1`.
[Full native/analysis artifact identities](artifact-manifest.json) preserve all
saved checkpoints, maps, numerical arrays, logs and failure receipts without
putting large checkpoints in Git. [Per-camera CSV](per-camera.csv),
[complete diagnostic summary](summary.json), and
[native receipt summary](native-receipt-summary.json) are committed.

## What passed, and what remains incomplete

The corrected initialization gate **passed natively**, proving the exact
historical numerical state after the sole read-only illumination-tag projection.
The live Bell signature was retained and its actual state hash was
`8610c6e76e591bdb29f248b591c6cde4f6631007933fd4fd634bdcdd08bcaaa1`.
Its historical projection matched
`80b5015fe7333449c22f33861e00f9006583e609b1cc99a913dab9308cfae4e9`.
The earlier v1 initialization failure and its evidence remain preserved.

The 32-draw native/reference gate at the frozen 24 camera-58 locations passed:
maximum mean absolute RGB difference .000250485; pooled relative L2 .00224495;
precision adequate and zero component failures. This is the frozen native
admission control, not proof of absolute global rendering accuracy.

The saved history has exactly 6,210 finite loss/gradient rows. First warm-up
displacement was zero, second nonzero; the native first-two-update Adam checks
returned. The original LR schedule replays exactly. Illumination parameters had
zero recorded gradients, and all four saved illumination maps exactly match the
known Bell environment. Diffuse-white's material gradient is zero at all four
diagnostic boundaries. Native final route/hash verification cannot complete
because the run did not reach its endpoint.

The actual photometric-index prefix and all 6,210 CUDA sampling-ledger rows
verify, including request shape/type/device, consecutive RNG-state continuity
through evaluations, and actual random-value hashes at updates 1/2k/4k/6k.
**Paired O1 ledger and initial-state parity were not exercised.**

Three own-checkpoint roundtrips are inferred from the unchanged source and
completed post-load 2k/4k/6k maps. The file-only analysis only hashed those
checkpoints; it did **not** deserialize them. Native counters reconcile exactly:
40,194 shader calls, 29,788,717,056 shadow-ray slots and 20 component reverse
sweeps. All 128 views have complete maps at 0/2k/4k/6k.

The launcher records the owned container absent. The native `cleanup_verified`
flag remains false; it is set only on successful completion. The pinned cleanup
function has an exception-path `finally`, but we do not overwrite the false flag
or claim final resource telemetry that was never recorded. Peak GPU/RSS values
are unavailable. Owned outputs occupy 1,356,811,296 bytes across 12,823 arm files,
well below the 8 GiB output limit. The recorded error is timeout, not a numerical
or output-cap exception. The frozen full-completion verifier correctly rejects
this batch.

## Partial reconstruction and physical recovery

These are **intermediate diagnostics**, not substitute endpoints. Scores use the
same frozen oracle-assisted common observations, original oracle linear RGB and
unchanged physical definitions. No material truth entered optimization.

| Oracle saved state | Fitting RGB RMSE | Held RGB RMSE | Held Q median / p95 | Held major MAE | Held minor MAE | Held orientation eligible |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | .0237857 | .0215362 | 1.60441 / 3.13118 | .149277 | .284870 | 0 / 19,516 |
| 2k | .00213998 | .00183597 | .536887 / 1.18618 | .030119 | .123413 | 18,968 / 19,516 |
| 4k | .00131988 | .00128330 | .497134 / .590673 | .103490 | .032459 | 0 / 19,516 |
| 6k (partial) | .00120890 | .00110435 | .471477 / .610446 | .091099 | .010527 | 18,968 / 19,516 |

At the latest complete saved state (6k), split metrics are:

| Metric | Fitting (483,062) | Validation58 (4,091) | Held views (19,516) |
| --- | ---: | ---: | ---: |
| RGB relative L2 | .020590 | .022338 | .022064 |
| Diffuse RGB RMSE | .001338 | .000734 | .001120 |
| Specular RGB RMSE | .001670 | .000860 | .001284 |
| Q median / p95 | .440793 / .601698 | .506637 / .622319 | .471477 / .610446 |
| Major width MAE / signed bias | .079681 / −.071787 | .094156 / −.093887 | .091099 / −.087933 |
| Minor width MAE / signed bias | .009694 / +.001161 | .012325 / +.011823 | .010527 / +.003713 |
| Log-mean / log-ratio MAE | .114975 / .251430 | .113903 / .333019 | .126435 / .289929 |
| Base-color channel MAE | .004589 | .002506 | .004476 |
| Metallicity MAE | .023397 | .017922 | .022727 |
| Eligible orientation median / p95 (degrees) | 16.220 / 73.129 | 30.774 / 70.890 | 18.117 / 70.637 |
| Q≤.05 observations | 1,579 | 4 | 38 |

All widths are sorted **Beckmann widths**, not Blender/GGX roughness labels.
The receiving and transported source-oracle Q errors coincide to numerical
precision on this oracle arm; their true-label Q shift is at most 4.20e−14
relative. There are no minor-floor or major-ceiling observations at 6k under the
existing saturation definitions. Error distributions, tails, grazing/weak-truth
cohorts and complete coverage accounting remain in the summary,
[cohort CSV](cohorts.csv) and per-camera artifacts. The full detailed per-camera
JSON remains at the separate `...-partial-analysis-v2/per-camera.json` path,
hash-bound by the manifest. These are observation-weighted metrics, not uniform
surface-area means.

Low RGB error coexists with substantial Q error and major-width underestimation
**already on oracle geometry**. Minor-width and scalar-material recovery are much
better at 6k than at initialization, but there are tradeoffs: for example, held Q
p95 is slightly worse at 6k than 4k, and scalar errors also change. Do not select
the most favorable intermediate checkpoint or infer a converged solution.

Prediction anisotropy is below the frozen gap eligibility threshold everywhere
at 0 and 4k. Orientation error is undefined there, not zero. The intersection of
eligible observations across all four states is empty, so no all-state
common-subset orientation improvement can be claimed. Individual conditional
angle distributions retain their explicit counts. No chart-versus-ambient or
oracle-versus-O1 comparison is available.

Diffuse/specular errors partially cancel: the implied error-vector cosine at 6k
is −.698 fitting and −.585 held. Thus total RGB alone also hides component error.
[Component diagnostics](component-error-cancellation.json) state the linear-MSE
identity and float32 addition caveat. This is an observed residual relationship,
not a causal parameter intervention or evidence of geometry-induced compensation.

## Optimization and uncertainty

The original Charbonnier is `sqrt(sum_RGB(error²) + .001)`, with mathematical
floor **.0316228**. Last-500 mean raw loss .0316987 is only .0000759595 above that
floor. Its visual plateau does not establish convergence. Gradients remain
nonzero and physical fields evolve. The original 100k cosine horizon was not
compressed; the planned 10k endpoint is still absent.

![Loss floor and RGB diagnostics](loss-floor-aware.png)

[Gradient probes](gradient-summary.json) retain separate photo, material,
energy, specular and diffuse-white contributions and gradient interactions.
They do not identify the causal effect of any regularizer without an intervention.
Known illumination did not drift. Remaining errors can involve weak cues,
optimization, priors and finite native estimation; this partial history cannot
separate those explanations or establish an irreducible material ambiguity.

At 6k, native eight-draw RGB SE RMS is .000134 fitting, .0000817 validation and
.000107 held. Saved coarse/fine reference RGB differences are .0000431,
.0000377 and .0000411 RMS respectively. These are smaller than the corresponding
RGB residuals, but neither diagnostic is a bound on absolute accuracy; native
diffuse sampling can have deterministic error not captured by draw variance.
[Archived-reference uncertainty](archived-reference-uncertainty.json) uses saved
arrays only, with no new integration or threshold changes.

## Separate strict offline angular replay failure

No acceptance tolerance was changed. Of 2,026,676 saved state-observation rows,
643 orientation values exceed the existing **2e−12-degree** replay bound. Maximum
difference is **1.50375e−10 degrees**. Every other physical metric replays within
the original bound; Q's maximum difference is 4.00e−15, and all orientation
eligibility flags match exactly. Summaries retain the saved native angles and
explicitly preserve the strict replay failure.

The worst case is step6k/camera77/pixel6598: native .004847420461° versus host
.004847420612°. Its reconstructed cosine versus replayed dot product differs by
2.22e−16. This demonstrates amplification of machine-scale differences near the
ill-conditioned arccos endpoint. Host NumPy is 1.21.5 versus native 1.24.4; the
exact library/platform contribution is not isolated. The original bound remains
failed. Future file-only resolution should use the matched numerical runtime or
a prospectively reviewed conditioning-aware replay check, preserving physical
error definitions and eligibility. No new material rendering is needed.

## Runtime diagnosis and smallest next task

The timeout interrupted `budget()` while recursively scanning output files.
The unchanged source scans the full growing tree **twice per shader call**, plus
once per training iteration and diagnostic boundary: 86,602 successful scans are
inferred from executed work, before the interrupted next iteration. A read-only
host scan of the final tree takes .196–.307 seconds (median .200 seconds).
This is not a native wall-time breakdown and must not be multiplied by a static
final-tree cost to claim an exact fraction of past runtime.

| Saved state | Evaluation artifact span (minutes) | Previous evaluation → checkpoint (minutes) |
| ---: | ---: | ---: |
| 0 | 8.66 | — |
| 2k | 21.33 | 6.44 |
| 4k | 34.42 | 11.14 |
| 6k | 47.85 | 16.04 |

Each state adds 3,075 files to its visualization directory. Both evaluation and
training spans grow with this tree. Filesystem timestamps include bookkeeping
and serialization and are not GPU timers. Together with the interrupted stack
and source structure, they strongly motivate removing repeated inventory scans;
they do not constitute a controlled runtime attribution experiment.
[Source, timestamps and worst angular witness](source-and-timing-audit.json)
preserve these measurements and limitations.

The smallest next task is **file-only execution-efficiency repair**: replace
per-forward tree scans by verified accounting at actual writes, retaining the
same output-byte guard and mandatory reconciliation. Benchmark/validate it using
these saved files without constructing a model. Resolve the microscopic angular
replay issue separately without relabeling the failed gate as passed. Then freeze
and request one fresh complete pair using the unchanged scientific histories,
endpoint and visualization cadence. Do not automatically resume the 6k checkpoint,
retry, extend the current limits, skip views or reduce scientific checks.

The sharper four-condition relighting protocol remains prospective and separate.
It requires both verified 10k material fields, which do not exist here. Gate 12's
fixed-material discrepancy is not an optimized fitting bound. O1's controlled
perfect-synthetic-mask-assisted admission, O0's failed admission and the
oracle-assisted correspondence restriction remain unchanged. No segmentation,
unknown-light recovery, additional material variant or geometry training ran.

## Visualization access

All 128-view numerical maps and images remain in the native `K1-Oracle/step-*`
directories. The committed partial trajectory figure and all five held-camera
progression sheets use identical scales and are labeled incomplete. Magenta is
unscored foreground, not a black prediction. Metrics use unclipped arrays;
display RGB alone is clipped at one. Companion PDFs are included.

![Partial trajectories](partial-trajectories.png)

![Camera105 partial progression](camera-105-partial.png)
