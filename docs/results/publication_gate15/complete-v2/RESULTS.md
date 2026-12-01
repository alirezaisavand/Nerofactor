# Gate 15 — Matched illumination information and Bell material recovery

**PROCEED.** At the fixed 10,000-update endpoint, rotated-L2-only training (L1) reduced held median relative Q error by 68.1% versus original broad-light training (L0). L1 also had the lowest held RGB error under both lights. The equal-budget mixture (L01) recovered less typical anisotropy than L1 despite stronger local information. L01 had the lowest Q p99. These results support using L1 as the next recovery baseline while investigating its remaining tail errors.

## Fixed-endpoint physical recovery

All arms use the same oracle mesh, K1 recipe, seed 6033, 512 observations per update, and 5,120,000 fitting exposures. L01 uses 2,560,000 exposures per light in the frozen L0/L1/L1/L0 batch schedule. Initial weights and the initial broad-light material maps and renders matched exactly. The actual fitting indices and random proposal tape matched across all histories. L0 is the archived Gate 13 history, L1 is the original Gate 15 history admitted offline for use of its numeric exports, and L01 is the successful continuation. L1's original native finalization failure retains its original status. [Offline L1 admission](../offline-l1-admission-v1.json) · [Original failure and replay](../failure-v1/RESULTS.md) · [Continuation protocol](../../../protocols/BELL_ILLUMINATION_RECOVERY_GATE15_V2.md).

| Metric on 19,516 held observations | L0 | L1 | L01 |
| --- | ---: | ---: | ---: |
| Relative Q median / p95 / p99 | .4639 / .5997 / .6494 | **.1482 / .3593** / .7190 | .4100 / .5791 / **.6269** |
| Count with Q error ≤ .05 | 67 | 1,002 | 0 |
| Major / minor width MAE | .09121 / .00994 | .02906 / .00896 | .08019 / .02805 |
| Major / minor width mean signed error | −.08813 / +.00003 | −.02276 / −.00162 | −.07745 / +.02804 |
| Median normalized width gap | .2307 | .4413 | .1604 |
| Width gap below .1 | 0 | 0 | 965 |
| Orientation eligible | 18,968 | 18,968 | 18,003 |
| Orientation median / p95 on 18,003 common eligible observations | 15.61° / 68.78° | 3.72° / 18.27° | 15.52° / 78.81° |
| Linear base-color / metallicity MAE | .00479 / .02369 | .00428 / .02329 | .00436 / .02227 |

Relative to L0, L1 improved Q on 18,769 held observations and reduced p95 by 40.1%, while its p99 worsened on all five cameras. L1 recovered a median width gap closer to the true Oracle gap of .480. L01 improved Q relative to L0 on 13,494 observations, but improved on L1 at just 817. Its Q p99 was 12.8% lower than L1's. It overestimated the minor width on average and attenuated the gap further than L0. The median Q ordering was the same on fitting, validation and held sets. This is a fixed-seed, single-scene comparison, and these spread and tail statistics do not measure variability across training runs. [Physical error distributions](held-physical-distributions.pdf) · [All states, per-view and split metrics](summary.json).

## Image fit and held illumination

| Held light and error | L0 | L1 | L01 |
| --- | ---: | ---: | ---: |
| Broad RGB RMSE / relative L2 | .001062 / 2.12% | .000753 / 1.51% | .001251 / 2.50% |
| Broad diffuse / specular RMSE | .001112 / .001283 | .001083 / .001217 | .001120 / .001416 |
| Rotated-L2 RGB RMSE / relative L2 | .003157 / 6.20% | .001260 / 2.47% | .002523 / 4.96% |
| Rotated-L2 diffuse / specular RMSE | .001061 / .003231 | .001002 / .001452 | .001042 / .002573 |
| Diffuse–specular residual cosine, broad / rotated | −.615 / −.233 | −.791 / −.524 | −.534 / −.250 |

L1 had the lowest RGB RMSE on every camera under both held lights. Its gains in broad-light total RGB exceeded the gains in either component. The more negative residual cosine shows stronger cancellation and qualifies the size of the RGB gain as evidence of independently correct components. On rotated L2, L1 also cut specular RMSE by 55.1% versus L0. Within each light, the estimators are matched across arms. Broad uses the eight-draw native estimator against archived targets. Rotated L2 uses independent FP64 midpoint quadrature for all three arms, including the archived Gate 14 Oracle prediction. The cross-light difference in RMSE combines a change in illumination with a change in estimator.

Both evaluations are held-view. Rotated L2 is also unseen for L0, and the broad light is unseen for L1. Both lights were seen during L01 training. The third illumination remains reserved. Exposure is one and indirect light is zero. The two evaluated lights have equal integrated RGB and differ in ambient level, directional distribution and peak radiance. The single-light comparison establishes an effect of this acquisition change as a whole.

Of 81,920 held raster pixels, 19,516 are common foreground, 62,074 are defined background, and 330 are undefined foreground. The paired table uses common foreground. The complete per-camera metrics preserve the raster denominators. Pooled eight-draw standard errors for broad RGB range from .000106 to .000112 across arms. Rotated-L2 RGB contrasts changed by 1.01e−6 to 2.22e−6 RMS between integration grids. These diagnostics quantify stochastic variation and resolution sensitivity, with absolute bias still possible. [Camera 11 held comparison](camera-11-held-comparison.pdf) · [Components, coverage and paired uncertainty](held-diagnostics.json).

## Optimization and local information

L1's held Q median improved at every saved training evaluation from 2k through 10k. L01 improved from .408 at 2k to .250 at 6k, then worsened to .474 at 8k and finished at .410. At 8k its median gap was .025 and only 1,005 held orientations were eligible. Its final gap recovered to .160, and its Q p95 worsened from .424 at 6k to .579 at 10k. The final endpoint governs the comparison. In the last 100 matching-light batches, mean RGB loss above the Charbonnier floor was 7.20e−5 for L0 on broad, 1.26e−4 for L1 on rotated L2, and 9.13e−5 / 3.45e−4 for L01 on broad / rotated L2. These trajectories show that the same exposure budget and improved local conditioning did not prevent a decline in physical recovery during mixed-light optimization. They do not isolate reduced exposure to the stronger light, batch order, prior interaction or optimization dynamics as a cause. [Training trajectories](trajectories.pdf).

The cached 12-probe analysis includes base color and metallicity alongside three log-tensor coordinates, with a fixed total exposure normalization. L0/L1/L01 have full numerical rank on 4/5/11 probes. On the five three-view probes, median smallest nuisance-projected tensor singular values were 2.75e−5 / 8.90e−6 / 3.11e−4. The median full-Jacobian grid operator changes across all probes were 5.09e−7 / 1.30e−6 / 1.09e−6, and the median secant-step changes were 2.65e−8 / 3.14e−7 / 2.23e−7. Seven probes have only two views, which bounds single-light rank by six. The three-view subgroup still shows a stronger weak-mode response for L01. Thus the improvement in local information survives the equal-budget normalization and nuisance projection.

The descriptive Spearman correlations between minimum projected tensor singular value and nearby endpoint Q error were −.191, +.755 and +.064 for L0, L1 and L01 across 11 geometrically associated points. These local linear spectra do not by themselves predict full-field neural recovery. Retain the full scaled, nuisance-aware information matrix as a candidate for designing optimization, with the small local panel and existing numerical error estimates explicitly accounted for. [Cached sensitivity spectra](../failure-v1/cached-sensitivity.pdf) · [Full probe spectra and associations](summary.json).

## Execution and next experiment

L01 completed in 1,497.2 s, versus archived 1,507.2 s for L0 and 1,517.3 s for L1. It used exactly 60,992 shader calls, 45,222,371,328 shadow slots, 30 component sweeps, and five owned checkpoint roundtrips. The independent held phase took 307.1 s, with 6,395,002,880 shared shadow and environment directions each and 12,790,005,760 BRDF directions. All held component gates passed at the base grids. The worst maximum absolute channel difference was .000885 for RGB against the .003 limit. The worst pooled relative L2 was .000844 for specular against the .002 limit. The final file-only replay retained the saved angles across 9,120,042 observations, including 9,303 near the conditioning boundary. Both new containers exited successfully and were verified absent. The continuation produced zero new reference observations. The archived reference and sensitivity sweep took 5,892.6 s. [Native held receipt](held-receipt.json) · [Publication manifest](publication-manifest.json).

Use L1 as the control for one matched-budget observability-aware optimization experiment aimed at reducing its Q tail while retaining median and p95 recovery. Predeclare a fitting-only rule based on the scaled full information matrix and nuisance projection. Evaluate physical changes at the fixed endpoint and keep Chart/Ambient as a separately matched comparison. The present evidence favors this targeted intervention over repeating a balanced L01 schedule or designing a larger standalone probe sweep.
