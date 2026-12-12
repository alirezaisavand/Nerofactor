# Gate 34 V3 · Bear geometry at 150k

**The paired screen is complete and verified. Prioritize a foreground-only mask control next.** Continuous inner normalization improved typical held body depth and recovered more foreground rays. The original arm retained better loose-tolerance surface completeness and slightly better tray-wall height accuracy. Neither recovered the tray recess or floor ridges. These results show that the initialization change remains consequential at 150k, with mixed local effects and little change in the dominant tray error. [Frozen V3 protocol](../../../protocols/BEAR_GEOMETRY_SCREEN_GATE34_V3.md) · [Full numerical results](analysis.json)

A is the original normalization and B is continuous 1.001. Both histories used seed 6033, initial mask .1, stability 3, the original absolute schedules and the 300k learning-rate horizon, with fixed termination at 150k. The only programmed treatment was the inner denominator. Gate 31's 300k geometry is contextual because its training budget and initial mask differ. The distances below use the normalized scan frame.

## Tray concavity, wall and floor detail

The fixed vertical scan-frame profiles show a filled tray in both arms. On common floor and rim locations, the scan's signed recess measure is **+.07729**. The recovered measures are **−.01640** for A and **−.01512** for B. The negative values mean the estimated rim median is lower than the estimated floor median in this measure. B reduces the recess bias by .00128, about 1.4% of A's error. The dominant concavity error persists. [X sections](tray-x-sections.pdf) · [Y sections](tray-y-sections.pdf) · [Held normals](held-normals.pdf)

| Three-method common profile measure | Original A · 150k | Continuous B · 150k | Gate 31 context · 300k |
| --- | ---: | ---: | ---: |
| Scan minus candidate recess | +.09369 | +.09242 | +.09674 |
| Absolute inner-wall height error, median / p95 | .02440 / .05560 | .02590 / .05626 | .02295 / .05606 |
| Absolute wall inclination error, median / p95 | 69.50° / 79.05° | 71.08° / 79.80° | 67.86° / 76.71° |
| Floor relief absolute error, p95 | .0009992 | .0009934 | .0009989 |
| Candidate absolute floor relief, p95 | .0000421 | .0000382 | .0000613 |

All 7,720 scan floor and 1,667 scan rim locations are present on each method's own support and both intersections. The three-method wall denominator is **515 of 757**. The A–B intersection contains **516**, with the same recess and relief results and wall-height p95 .05560 versus .05626. On their own supports A has 538 wall hits, B has 516, and Gate 31 has 532. Wall inclination is measured from the horizontal on these vertical first-hit profiles. It is a separate measure from the held-camera signed normal angles.

All 6,322 eligible floor stencils are retained. The scan's p95 absolute relief is .0009906. Both screening arms recover about 4% of that amplitude. The small reduction in B's relief error coexists with lower recovered amplitude. The scan's ridges are visible at the fixed 0.008-unit stencil scale and essentially absent in both candidates. [Floor relief and signed error](tray-floor-relief.pdf) · [Full tray scopes](analysis.json)

## Whole-object accuracy and support

Both meshes preserve the overall shape. B improves tight-tolerance surface F-score and median bidirectional distances. A improves the looser F-scores, mean symmetric distance and upper-tail completeness. The bidirectional measures use 250,000 fixed-protocol area samples in each direction per mesh. [Whole-object metrics](analysis.json)

| Metric | Original A · 150k | Continuous B · 150k | Gate 31 context · 300k |
| --- | ---: | ---: | ---: |
| Candidate to scan, median / p95 | .00485 / .07997 | .00403 / .08025 | .00355 / .08015 |
| Scan to candidate, median / p95 | .00444 / .02632 | .00353 / .02982 | .00294 / .04215 |
| Symmetric mean L1 | .01081 | .01110 | .01239 |
| F-score at .005 | .5422 | .5818 | .5965 |
| F-score at .010 | .7172 | .7027 | .6931 |
| F-score at .020 | .8471 | .8071 | .7828 |
| Held silhouette IoU | .95335 | .95737 | .95972 |
| Held missing / excess on own support | 11,277 / 5,376 | 9,793 / 5,430 | 8,946 / 5,437 |

The ten held images contain 351,630 reference foreground positions out of 1,966,080 raster slots. The three-method intersection contains **339,106** positions (96.44%), with **337,184** eligible for signed normal errors. The A–B intersection contains **339,508** positions (96.55%), with **337,586** normal-eligible. Across that A–B intersection, whole-object absolute depth median is .00772 versus .00605, with nearly equal p95 (.15618 versus .15598). Signed normal median is 4.99° versus 4.70°, and p95 is 79.14° versus 77.70°. On own support, the corresponding depth medians are .00773 versus .00609, and normal p95 is 79.13° versus 77.57°. The shared-support result preserves the typical improvement even after removing B's additional hits. [Held support](held-support.pdf) · [Shared-support error maps](held-errors.pdf)

| Held A–B region | Common / reference | Normal-eligible | Absolute depth median / p95, A → B | Signed normal median / p95, A → B |
| --- | ---: | ---: | --- | --- |
| Bear body | 195,488 / 201,427 | 193,972 | .00510 / .01877 → .00348 / .01474 | 3.60° / 17.35° → 3.40° / 17.88° |
| Tray floor | 63,071 / 63,071 | 63,071 | .12486 / .17601 → .12513 / .17742 | 3.70° / 26.36° → 3.19° / 26.24° |
| Tray inner walls | 18,658 / 20,199 | 18,616 | .03301 / .10464 → .03431 / .10383 | 83.19° / 94.56° → 81.68° / 93.12° |
| Tray rim | 14,447 / 16,262 | 14,447 | .00837 / .01507 → .00713 / .01306 | 18.57° / 57.08° → 19.93° / 57.11° |

On own support B gains 1,277 body and 174 rim hits and loses 117 wall hits. Every held floor ray in both candidates exceeds .02 absolute depth error. Its signed median is positive, consistent with a surface too close to the camera across the recessed region. The body and rim show useful position changes. Wall normals and floor depth still reveal the large shared shape defect. The CSV retains own support and both intersection denominators, signed depths, p99 tails and severe-error counts for every region. [Regional distributions](held-regional-geometry.csv)

Both 512³ extractions passed the raw-SDF and orientation gates. The original and continuous meshes have 233,176 and 235,076 faces, respectively, with one edge-connected component each and no open, nonmanifold or inconsistently wound edges. Native fitting support met the frozen diagnostic thresholds in both arms. Precision was 99.25% versus 99.08%, and recall was 99.15% versus 99.35%. B includes 25,676 fewer missing fitting foreground hits and 21,563 more excess hits. High mask agreement and closed topology coexist with the filled tray. [Original extraction receipt](original-extract-receipt.json) · [Continuous extraction receipt](continuous-extract-receipt.json)

## Initialization, late sampling and trajectories

Each 1k network fingerprint exactly matches its own accepted archive, with zero difference in all compared numeric witnesses. Gate 33 previously showed large trajectory divergence after the subthreshold inner hinge at iteration 724 and unequal Adam second moments late in the prefix. At the coarse 1k screen B had lower silhouette IoU and worse body depth. At 150k B has higher held IoU and lower body depth error on the common rays. The changes in ranking across checkpoints and extraction resolutions argue against selecting a final recipe from the early snapshots. The experiment has one seed and only one dense endpoint per arm. It leaves the timing of late geometry changes and generalization open. [Gate 33 initialization](../../publication_gate33/complete-v1/RESULTS.md) · [A prefix gate](original-prefix-regression.json) · [B prefix gate](continuous-prefix-regression.json)

The initial shuffle CPU RNG states match across arms. The states before and after the second shuffle differ. The saved composed ray vectors contain **zero matching slots out of 67,633,152** across arms. Each remains a verified bijection of the same pool and the late cursors match. The endpoint contrast therefore includes the realized late ray-order divergence under the unchanged sampling algorithm. The captures do not identify which native operation first separated the CPU RNG or estimate the contrast under a forced identical late ray order.

Camera 49 validation at 150k was 18.325 dB / .5235 SSIM for A and 18.194 dB / .5041 for B. The mean foreground/background mask terms over the final 1,000 updates were .001710 / .002045 and .001679 / .002638, respectively, at coefficient 1.0 in both arms. These measures track optimization and mask fit. The geometric decision uses the frozen scan measures at 150k. [Validation trajectory](validation-trajectories.pdf) · [Mask trajectories](mask-trajectories.pdf)

## Execution and next experiment

Both native histories completed 150,000 updates and 150 validations, with exactly four owned CPU checkpoint reads across training and extraction. All four native phases, the verifier and the host exited zero and each owned container was recorded absent. Native training wall times were 6 h 27 m 54 s and 6 h 25 m 56 s. Frozen offline work was 3,932,160 held ray positions, 71,688 profile rays and 1,000,000 distance queries. The verified 149k and 150k captures tie the complete states to the composed ray order, RNG arrays, loader yield counts, scheduler and next-ray witnesses. Both native successor records are present at 149,001. This confirms the artifacts for a future replay. Exact restoration has not yet been demonstrated. The reporting and integrity check used existing numeric captures and performed no training, checkpoint deserialization or additional scientific rendering. [Verification](verification.json) · [Execution manifest](execution-manifest.json) · [Continuation verification](continuation-verification.json)

| Priority | Next experiment | Rationale |
| ---: | --- | --- |
| 1 | Foreground-only versus combined mask supervision at matched 150k | Tests whether the background term of the mask objective contributes to filling the recess. Hold the remaining objectives and schedules fixed, record realized ray-order agreement and use matched scan-frame recess, wall, relief and body support as primary measures. The present experiment does not isolate this cause. |
| 2 | One stronger continuous stability contrast | The researcher reports that stronger stability historically improved eventual tray reconstruction. Preserve that hypothesis and isolate coefficient strength from the denominator shape in a separate matched study. |
| 3 | Longer stability window or longer weak-mask schedule | These answer different timing questions. Defer both until a controlled contrast identifies a useful intervention. |
| 4 | Continue both present histories to 300k | Useful if full-budget normalization ranking is required for the paper. The shared tray defect and small mixed local differences make it a lower immediate priority. Preserve both captures and require the bounded 149k restoration replay and separate approval before any extension. |

Retain Gate 31 and its 10k/100k material endpoints. Preserve all earlier Gate 34 freezes and failed-run evidence. Sphere reference authentication remains pending and Smoothcylinder remains reserved for independent confirmation.
