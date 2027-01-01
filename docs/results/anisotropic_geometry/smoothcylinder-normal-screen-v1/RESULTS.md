# Smoothcylinder StableNormal reliability screen

**The frozen cap reliability gate failed.** All 89 fitting images were predicted and verified. The launcher stopped after offline admission. It created no training targets and ran zero geometry updates, checkpoint reads, new mesh extractions or held renders. Keep the original T-A control.

## Fitting-view normal accuracy

The errors below are medians across eligible views of the indicated per-view signed angular error quantiles. Usable coverage counts qualified depth-reference normals paired with a valid, camera-facing prediction. The rim was a descriptive cohort.

| Region | Passing / eligible views | Usable / qualified pixels | Median / p90 / p95 |
|---|---:|---:|---:|
| Top cap | 39 / 74 (52.7%) | 9,769,317 / 9,912,234 (98.6%) | 11.58° / 19.75° / 20.31° |
| Sidewall | 69 / 70 (98.6%) | 8,688,054 / 8,749,796 (99.3%) | 4.14° / 6.59° / 7.01° |
| Rim | Descriptive, 89 eligible | See per-view counts | 7.25° / 17.58° / 27.40° |

The cap needed 60 of 74 views to pass all three per-view checks. Of the 35 failures, 28 exceeded the 20° median limit, 25 exceeded the 40° p90 limit, and seven missed 90% usable coverage, with overlapping counts. All 12 cap views above 75° camera elevation failed. Cameras 75 and 72 had full usable cap coverage but p90 errors of 75.88° and 74.37°. The sidewall's single failed eligible view was camera 11, with p90 78.75°. The rim also showed large local tails, including 81.64° p90 on camera 75.

The contact sheet shows a smooth change in cap normal direction across several high-angle predictions, where the depth-derived optical normal is nearly constant. In the prespecified examples 1, 51, 75 and 99, a file-only check on qualified cap pixels within scene radius .08–.26 found median signed horizontal radial components of −.534, −.259, −.561 and −.577. Negative values point inward. This confirms systematic tilt rather than simple loss of prediction coverage. The variation appears in views with strong circular reflections, but the fixed acquisition cannot establish that anisotropy or the highlights alone caused it. The strong sidewall scores do not justify using the frozen prior to correct the cap.

## Geometry status

There is no guided cap elevation, planarity, depth, signed-normal, silhouette, or RGB result, and no before/after-supervision trajectory. The historical T-A cap still has +.02826 scene-unit median interior elevation and +.05367 central elevation at 50k. Its 50k own-support top-cap depth median/p95 are .04086/.08088 and the top-cap normal p95 is 18.76°. See the accepted control for sidewall, rim and the historical 150k/300k trajectories. [Verified T-A control](../smoothcylinder-native-transfer-complete/RESULTS.md)

## Execution evidence

All 89 original-resolution numeric predictions, validity masks and input identities verified. The model loaded in 6.55 s and inference took 81.38 s in total on GPU 0. Per-image median and p95 latencies were .910 s and .912 s, with 8.92 GiB peak CUDA allocation. Prediction, CPU admission and the persistent host launcher exited zero. Exit zero records completion of the conditional protocol with a negative admission outcome.

[Fitting-view comparison panels](prior-examples.webp) · [Per-view angular errors by elevation](angular-reliability.png) · [Frozen gate and per-view statistics](prior-admission.json) · [Supplementary diagnostics](prior-diagnostics.json) · [Execution manifest](execution-manifest.json)
