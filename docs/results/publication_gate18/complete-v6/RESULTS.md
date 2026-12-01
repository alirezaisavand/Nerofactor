# Publication Gate 18 — Independent Cat confirmation

**PROCEED with Final-Ambient as the primary material representation candidate.** At the fixed 10,000-update endpoint, Cat replicates the matched Ambient advantage seen on Bell and Donut. Ambient reduces held-out median relative tensor error by **82.1%**, Q p95 by **69.8%**, and independent unseen-light RGB RMSE by **50.6%** relative to Final-Chart. On Cat, Ambient also leads K1 in pooled Q, both width MAEs and independent RGB. K1 is a project recipe-level comparator and remains the strongest absolute reconstruction reference on dense Bell. [Frozen protocol](../../../protocols/CAT_INDEPENDENT_CONFIRMATION_GATE18_V6.md)

Cat uses the pretrained mesh as a benchmark-defined oracle. The three histories use the same 128² calibrated acquisition, seed 6033, known directional L1, zero indirect light, and independently generated analytic material observations. Chart and Ambient share initialization in physical space, scalar heads, renderer, proposal tapes, priors and optimizer. K1 differs in its initialization, sampler and training recipe. The experiment tests physical inverse rendering on a reserved object under known geometry and light.

## Held-out material recovery

All three final states use the same 21,845 observations. Q is relative Frobenius error. Widths are sorted Beckmann widths. Bias is prediction minus oracle. Base-color MAE averages the linear RGB channel errors. Orientation uses the unoriented principal axis modulo π.

| Metric | Final-Chart | Final-Ambient | K1 |
| --- | ---: | ---: | ---: |
| Q median / p95 / p99 | .40340 / .60542 / .64677 | **.07214 / .18269 / .21043** | .40684 / .63234 / .66081 |
| Q ≤ .05, count | 16 | **7,687** | 3 |
| Major width MAE / bias | .06760 / −.06310 | **.01542 / −.00755** | .06874 / −.06474 |
| Minor width MAE / bias | .02635 / +.02604 | **.00658 / +.00261** | .02526 / +.02526 |
| Signed minor-width error p95 | +.04962 | **+.01241** | +.03557 |
| Median predicted anisotropy gap | .22749 | .46367 | .22484 |
| Individually eligible orientation | 21,650 | 21,379 | 21,656 |
| Common-eligible orientation median / p95 | 16.92° / 80.09° | **0.80° / 1.78°** | 16.92° / 79.99° |
| Base-color / metallicity MAE | .00594 / .03095 | **.00398 / .02369** | .00671 / .03202 |
| Metallic bias | −.02757 | −.01234 | −.02928 |

The orientation row uses 21,373 observations eligible for all three methods, which is also the matched Chart/Ambient common subset at 10k. Individual eligibility requires both gaps to be at least .1. Compared with Chart, Ambient has 271 fewer individually eligible rows and a substantially lower orientation tail on the common rows. The held truth has median gap .49007. The major-width underestimation and minor-width overestimation for Chart and K1 compress their predicted gaps. Ambient reduces both width MAEs by 77.2% and 75.0% against Chart. The frozen width floor and ceiling counts are zero for all three.

| Fixed held cohort | Rows | Q median / p95, Chart | Q median / p95, Ambient | Q median / p95, K1 |
| --- | ---: | ---: | ---: | ---: |
| Near-isotropic truth | 189 | .635 / .749 | **.046 / .093** | .594 / .677 |
| Grazing | 124 | .429 / .632 | **.098 / .202** | .430 / .621 |
| No nearby fitting view | 184 | .506 / .673 | **.077 / .175** | .497 / .633 |
| One nearby fitting view | 695 | .469 / .650 | **.071 / .178** | .468 / .627 |
| Two or more nearby fitting views | 20,966 | .402 / .604 | **.072 / .183** | .406 / .633 |
| No nearby fitting highlight | 12,085 | .396 / .607 | **.065 / .166** | .403 / .638 |
| Held-view highlight | 2,186 | .436 / .627 | **.076 / .188** | .439 / .655 |

On near-isotropic truth, median predicted gaps are .269, .027 and .217 for Chart, Ambient and K1. Near-isotropic rows remain in Q, width and rendering metrics. The geometry-based fitting-coverage cohorts use the original distance and normal rules. The 184 uncovered rows give limited evidence about sparse acquisition. Ambient lowers Q median in every held camera, with .066–.090 compared with .383–.429 for Chart and .393–.426 for K1. [Per-camera, cohort and complete distributions](summary.json)

## Optimization and independent rendering

Chart and Ambient start at the same held Q median of 1.436 and the same scalar and RGB predictions. Ambient leads by the 2k capture and reaches Q median .075 and p95 .173 at 4k, then retains similar accuracy through 10k. Chart's median changes from .382 at 2k to .403 at 10k as held native RGB RMSE falls from .00309 to .00261. K1's Q median reaches .365 at 6k and returns to .407 at 10k. These trajectories show that additional photometric progress can coexist with flat or worse physical recovery. All primary scores use the fixed 10k checkpoint. The final 100 updates' mean Charbonnier loss above floor was .000345, .000091 and .000371 in Chart, Ambient and K1 order. Native linear fitting/validation/held RGB RMSE is .002579/.002471/.002606 for Chart, .001015/.000962/.000968 for Ambient and .002675/.002528/.002698 for K1. [Trajectories](trajectories.pdf) · [All checkpoint and split metrics](trajectory.csv)

The independent evaluator uses shared geometry, visibility, material units, fixed linear exposure and FP64 Kurt/Beckmann integration. L1 was used in training. The +90° Y rotation of the broad Bell environment was reserved for unseen-light evaluation.

| Field | L1 RGB / diffuse / specular RMSE (×10⁻³) | L1 RGB relative L2 | Unseen RGB / diffuse / specular RMSE (×10⁻³) | Unseen RGB relative L2 |
| --- | ---: | ---: | ---: | ---: |
| Final-Chart | 2.558 / 1.126 / 2.685 | 5.226% | 1.254 / 1.328 / 1.628 | 2.530% |
| Final-Ambient | **.795 / .912 / 1.036** | **1.625%** | **.619 / 1.048 / 1.182** | **1.249%** |
| K1 | 2.651 / 1.116 / 2.785 | 5.415% | 1.255 / 1.316 / 1.657 | 2.532% |

Ambient improves pooled independent RGB over Chart by 68.9% under L1 and 50.6% under the unseen light. Ambient has lower independent RGB error on all five cameras under both lights. Under the unseen light, all three methods have negative diffuse–specular squared-residual cross terms, from −2.11e−6 to −2.90e−6. Ambient's .619e−3 total RMSE is lower than either component (1.048e−3 diffuse, 1.182e−3 specular). The joint component improvement and cancellation can coexist. The evidence associates more accurate material fields with better relighting in this matched test. It does not isolate the effect of any single material coordinate.

The five held cameras contribute 5,037 / 3,943 / 3,546 / 4,890 / 4,429 observations (11 / 105 / 114 / 17 / 76). The 81,920-pixel raster includes 60,075 known black background pixels and zero undefined foreground. Full-raster RGB RMSE in Chart/Ambient/K1 order is .001321/.000411/.001369 under L1 and .000647/.000320/.000648 under unseen light. [Held-light scores](held-lights.pdf)

![Camera 11 under the reserved light, with common-scale linear RGB errors](camera-11-unseen.png)

The figure uses the first held camera, fixed unit exposure and standard sRGB previews. Gray denotes background. The error scale is shared at 0–.008 linear RGB RMSE. [Figure PDF](camera-11-unseen.pdf)

## Numerical and execution checks

- All four phases exited 0 with their containers absent. All histories returned exactly 10,000 optimizer steps and recorded the six prescribed states and five fresh checkpoint roundtrips. The 16 fitting cameras supplied 68,215 observations for 5,120,000 exposures per arm, or 75.06 effective passes. The one validation view has 4,861 observations. The total support is 94,921 observations across 22 views. Offline verification checked 9,993 native and 30 held integration artifacts. The paired photometric, sampling and Gaussian ledgers match byte for byte. Each arm passed its own randomized compatibility and precision checks with zero failing channels. No learned-light optimizer state or updates occurred.
- The frozen analyzer completed again from saved files. It retained every original gate and reproduced the archived counts and comparison metrics. Reporting-level percentiles of FP32 predicted gap and widths differ by up to 5.96e−8 across host replays. The publication package retains the archived analysis bytes. The conditioning-aware orientation replay covered 1,708,578 observations with zero conditioned cases and maximum angular delta 1.42e−14°. [Offline replay](offline-replay.json) · [Run analysis manifest](run-analysis-manifest.json)
- Independent integration passed every component gate at 256²/512² without high-grid refinement. Maximum absolute / relative grid differences were .001066/.001386 for the admitted L1 truth, .000698/.001483 for held L1 and .000215/.000294 for the held unseen light. The largest pooled two-grid change in total RGB residual was 3.39e−6 (L1) and 5.90e−7 (unseen), small compared with the between-method difference. These are grid-change witnesses. The known native diffuse radial rule remains fixed.
- The measured native phase times were 767.0 s for Chart, 759.8 s for Ambient, 773.0 s for K1 and 960.6 s for independent held evaluation. Training required 58,036 shader calls and 44,591,652,864 shadow slots in total. Chart and Ambient each made 19,346 calls, and K1 made 19,344. Held evaluation required 14,316,339,200 shadow slots and the same number of environment directions, and 50,107,187,200 BRDF point-directions. Native measured time sums to 3,260.4 s, excluding the reused reference generation, launcher and offline work. Ambient has 516 more trainable parameters than Chart (1,486,100 vs 1,485,584), and its observed runtime is comparable. [Execution and publication artifact manifest](publication-manifest.json)

## Cross-object conclusion and next step

| Accepted acquisition | Matched Ambient versus Chart | Recipe-level context |
| --- | --- | --- |
| Dense Bell, three seeds | Median Q improves 5.3–24.0%, p95 14.4–29.0%, with better orientation tails at all seeds | K1-Dense retains lower p95 and both width MAEs at every seed. |
| Bell, directional L1 | Median Q .258 → .093, p95 .546 → .178, unseen RGB RMSE .001235 → .000768 | Ambient leads K1-L1 in pooled Q and RGB. K1-L1 retains lower unseen specular RMSE. |
| Donut, oracle known light | Median Q .520 → .306, p95 .951 → .687, unseen RGB RMSE .012771 → .007646 | K1 has lower Q median, minor-width MAE and slightly lower pooled unseen RGB RMSE. Boundary attenuation remains. |
| Cat, oracle directional L1 | Median Q .403 → .072, p95 .605 → .183, unseen RGB RMSE .001254 → .000619 | Ambient leads pooled Cat physical and rendering endpoints. |

Keep these comparisons within their own support, illumination and estimators. Cat adds one reserved object and one seed without object-specific estimator tuning. Its matched benefit includes the associated predictor parameterization. It supports advancing Final-Ambient while keeping K1 as an independent project recipe reference. [Dense Bell](../../bell_publication_seeds_v1/README.md) · [Directional Bell](../../publication_gate16/complete-v2/RESULTS.md) · [Donut physical recovery](../../publication_gate5/RESULTS.md) · [Donut relighting](../../publication_gate6/README.md)

The next controlled comparison should hold known illumination, target RGB, support, initialization, sampler and 10k budget fixed while evaluating Final-Ambient on Bell oracle versus the authenticated O1 reconstruction. Reuse the O1 handoff and common-support accounting, recompute geometry-specific visibility and report transported and receiving-surface Q alongside independent relighting. O1 is assisted by perfect synthetic masks. Then isolate unknown illumination on a fixed geometry with a matched known-light Ambient control and the strongest compatible D2 recipe. Report raw light radiometry and an optional evaluation-only global-gain diagnostic separately. This sequence tests geometry and light estimation one at a time and keeps the unseen light reserved. [O1 handoff](../../publication_gate12/O1-controlled-handoff.json) · [Existing matched geometry evidence](../../publication_gate13/complete-v3/RESULTS.md) · [Learned-light D2 evidence](../../publication_gate9/RESULTS.md)
