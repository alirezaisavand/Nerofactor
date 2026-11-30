# Gate 13 v3 matched recovery at 10,000 updates

**PROCEED.** Both fixed histories and the frozen file-only verification
completed. K1-O1 had 2.23× Oracle's held-out RGB RMSE and a higher median tensor
error. Oracle also retained substantial physical error despite its close RGB fit.
The comparison covers the admitted Bell v3 scene and oracle-assisted common
observations. O1 uses perfect synthetic masks. This is one matched seed under
the original known lighting.

## Completion and accounting

The approved commit was `b6e156f0303d2532ae160bf1f9aa17dc765dd682`, freeze
`e2579a78b1d823622a3051083de6bd28b46dca365aaa7366e9ebd48856dbe363` and
authorization SHA-256
`4e09dd68c06bf5355048efa0800d5f724a5a967a4566cae8f590852a8a1a5502`.
The launcher recorded both exits as zero and both containers absent. Each arm
completed five owned CPU checkpoint roundtrips and verified cleanup. Subsequent
review used the saved arrays and hashes. The v1 initialization failure, v2
timeout and strict v2 angular replay failure remain archived.

Initial live state SHA-256 matched exactly across the pair
(`8610c6e76e591bdb29f248b591c6cde4f6631007933fd4fd634bdcdd08bcaaa1`).
The historical projected initialization, all 10,000 photometric index batches
and both actual proposal ledgers verified. Matched weights can still yield
different physical tensors at different hit positions and normals. The largest
held-camera median initial Q difference, normalized by the reference Q norm,
was .00211. Native/reference compatibility passed for both arms, with pooled
relative L2 .00224/.00249 (Oracle/O1). Each arm recorded 60,960 shader calls,
45,221,191,680 shadow slots and 30 diagnostic reverse sweeps.

| Measured quantity | Oracle | O1 |
| --- | ---: | ---: |
| Native elapsed time | 1,507.16 s | 1,662.04 s |
| Peak observed bytes at accounting boundaries | 2,057,591,214 | 2,057,634,127 |
| Full output reconciliations | 8 | 8 |
| Saved-panel file timestamp span, across states | 146–156 s | 165–179 s |
| Host peak RSS | 5.51 GiB | 5.57 GiB |
| CUDA peak allocation | 307 MiB | 309 MiB |

Authorization copy to final analysis manifest spanned 3,359 s (56.0 min) by
file timestamps. The final arm exit marker to that manifest spanned 175 s,
including final receipt verification. The 6k Oracle panel's file span went from
2,871 s in v2 to 146 s in v3. These spans describe observed turnaround and do
not isolate accounting time from GPU, serialization or other host work. The
storage repair kept the inventory within the 8 GiB cooperative cap and verified
19,230 artifact hashes per arm. All 273 analysis artifact hashes also verified.

The orientation verifier checked 6,080,028 observations across both histories.
The maximum angle delta was 1.42e−14 degrees and the cosine fallback count was
zero. The original saved angles and exact eligibility flags enter the reported
angle metrics. [Execution evidence](execution.json) · [Frozen analysis manifest](artifact-manifest.json) ·
[Orientation replay](orientation-replay.json) · [Previous failures](../timeout-v2/RESULTS.md).

## Fixed endpoint on common support

Each cell lists Oracle / O1. RGB metrics use unclipped linear RGB. Q errors
are relative Frobenius norms. Widths are sorted physical widths and scalar MAEs
use the accepted base color and metallicity definitions.

| Metric | Fitting (483,062) | Validation (4,091) | Held-out (19,516) |
| --- | ---: | ---: | ---: |
| RGB RMSE | .001177 / .002606 | .000764 / .002069 | .001062 / .002371 |
| RGB relative L2 | .02005 / .04439 | .02051 / .05551 | .02121 / .04737 |
| Diffuse RGB RMSE | .001344 / .001846 | .000701 / .001218 | .001112 / .001596 |
| Specular RGB RMSE | .001694 / .002333 | .000803 / .001461 | .001283 / .001907 |
| Receiving Q median | .4395 / .5037 | .4818 / .5379 | .4639 / .5290 |
| Receiving Q p95 | .5889 / .5996 | .6100 / .6028 | .5997 / .6042 |
| Transported source-oracle Q median | .4395 / .5071 | .4818 / .5337 | .4639 / .5267 |
| Major width MAE | .07970 / .09270 | .09436 / .11139 | .09121 / .10697 |
| Minor width MAE | .00979 / .02861 | .00941 / .03925 | .00994 / .03127 |
| Base color MAE | .00495 / .00540 | .00254 / .00343 | .00479 / .00520 |
| Metallicity MAE | .02463 / .02325 | .01815 / .01801 | .02369 / .02266 |
| Receiving angle eligible | 447,239 / 0 | 4,088 / 0 | 18,968 / 0 |
| Receiving Q ≤ .05 | 2,950 / 0 | 4 / 0 | 67 / 0 |

Oracle's held-out angle median/p95 were 14.94°/68.10° among eligible
observations. O1's maximum held-out predicted gap was .0494 against the
frozen .1 threshold. The paired eligible count is zero for both receiving and
transported-source angles at 10k. Q and widths remain defined on the entire
common support.

Underestimation of the held-out major width occurred in both arms on average
(signed bias −.0881/−.1054). The minor width bias was near zero on Oracle
(+.00003) and positive on O1 (+.03127). Both findings persist under the
transported source-oracle target. The Q p99 was actually lower for O1 on held
views (.6185 vs .6494), even though its median and p95 were higher. A uniform
degradation claim would miss these tails and the small metallicity improvement.

The final eight-draw native RGB standard errors on held-out points were
1.06e−4/1.09e−4 RMS, with 1.03e−4 RMS for the paired difference. The diffuse
component has zero measured draw variation under these tapes. These errors
measure stochastic variation under the native estimator. The admitted reference
two-grid RGB difference on the same held support was approximately 4.11e−5 RMS
in the prior archive analysis. Neither quantity bounds absolute estimator bias.
[Metrics by state and split](metrics-by-state.csv) · [Endpoint pairing, uncertainty and cohorts](paired-endpoint.json) ·
[Archived reference uncertainty](../timeout-v2/archived-reference-uncertainty.json).

## Geometry, material errors and trajectory

Holding illumination, recipe, initialization and random proposal streams fixed,
O1 had higher receiving Q error at 15,295 of 19,516 held observations. The median
paired increase was .0757. Changing O1's reference from receiving-field truth to
transported source-oracle truth moved its median from .5290 to .5267. The median
coordinate-only reference shift was .000198, versus .01667 for projection
versus normal transport. Both diagnostics depend on correspondence and local
geometry. They are not additive decompositions of the learned error.

Local RGB compensation is consistent with the paired residuals. At 3,954 held
observations O1 had lower squared RGB error than learned Oracle and higher
receiving Q error. On the same held support, Gate 12's O1 fixed-true-material RGB
RMSE was .002088, versus .002371 for native learned O1. Learned O1 lowered the
per-observation RGB error relative to that fixed-material evaluation in 6,337
cases, including 5,214 with worse receiving Q than learned Oracle. The native and
independent estimators differ. These counts show local tradeoffs and do not
identify the RGB effect of a specific material change. The aggregate O1 fit
did not improve over the fixed true material on the held acquisition.

On the 272 held points with a normal difference above 15°, RGB RMSE was
.00106/.01125. On the 771 points with displacement above .01 it was
.000825/.00334. The 99 grazing points had a mixed Q effect and higher O1 RGB
RMSE. The held near-boundary cohort was empty at the declared threshold.
Any incident visibility difference occurred on all held common rows, so that
binary split provides no contrast there. The frozen per-camera analysis retains
the continuous incident disagreement fractions and their descriptive associations
with the residuals.

Oracle itself reached .00106 held RGB RMSE with a Q median of .4639 and residual
diffuse/specular cosine −.615. O1's held cosine was −.093. Original-light RGB
can therefore hide appreciable material error even on oracle geometry, with
component cancellation particularly pronounced in Oracle. Weak cues, priors and
optimization can all contribute. This matched pair identifies the aggregate
change with geometry under the frozen recipe, and the cause of individual
errors remains open.

The Charbonnier floor is `sqrt(.001)`. Mean training RGB loss in the final
100 updates exceeded it by 7.20e−5/2.94e−4. Width biases and eligibility changed
after the raw loss flattened. Both arms passed through near-isotropic states,
and O1's held Q median moved from .477 at 8k to .529 at 10k as eligible angles
went from 18,942 to zero. The primary result is the fixed 10k state. [Floor-aware trajectories](floor-aware-trajectories.pdf) ·
[Camera 105](camera-105-comparison.pdf) · [Camera 11](camera-11-comparison.pdf) ·
[Camera 114](camera-114-comparison.pdf) · [Camera 17](camera-17-comparison.pdf) ·
[Camera 76](camera-76-comparison.pdf).

## Support and next comparison

| Support accounting | Fitting | Validation | Held-out |
| --- | ---: | ---: | ---: |
| Oracle foreground | 491,697 | 4,155 | 19,846 |
| O1 foreground | 491,334 | 4,154 | 19,830 |
| Common scored foreground | 483,062 | 4,091 | 19,516 |
| O1 missing / excess | 680 / 317 | 6 / 5 | 32 / 16 |
| Oracle / O1 undefined foreground | 8,635 / 8,272 | 64 / 63 | 330 / 314 |
| Distance / normal failures on overlap | 6,503 / 3,938 | 47 / 36 | 232 / 146 |

Distance and normal failures can overlap. Facing failures and additional
positive-rule exclusions were both zero. Full-raster known-support scores keep
zero background contributions where defined. The two arms' known-support
denominators differ, so common foreground drives the paired claims. On held
views, 81,590/81,606 of 81,920 raster pixels have defined scores (Oracle/O1).

The next comparison pairs fixed-true and recovered material on each geometry
under the already specified unseen light. All ten endpoint exports and the
five common held-view supports have been bound by hash. The proposed experiment
uses zero checkpoint loads and zero optimization updates. It awaits a separate
execution freeze and approval. [Prepared input inventory](relighting-inputs.json) ·
[Relighting execution plan](RELIGHTING.md).
