# Gate 16 v2 — Ambient tensor recovery under directional illumination

**PROCEED with Final-Ambient as the control for one observability-aware optimization experiment.** In the matched Bell L1 comparison, Final-Ambient reduced held p95 relative Q error by 67.3% and unseen-light linear RGB RMSE by 37.8% compared with Final-Chart. The two methods used the same initial physical field, observations, tensor renderer, objective and sampling streams. K1-L1 remains a project recipe-level comparator. It retained the lowest independently integrated unseen-light specular error. [Frozen protocol](../../../protocols/BELL_TENSOR_DIRECTIONAL_GATE16_V2.md) · [Full metrics](summary.json) · [Publication manifest](publication-manifest.json)

## Fixed 10,000-update physical recovery

Errors use the frozen oracle geometry and identical support. Relative Q error uses the Frobenius norm. Widths are sorted Beckmann widths and biases are prediction minus truth. The gap is the difference of squared widths divided by their sum. Base-color MAE averages the linear RGB channel errors. Director error is modulo π and requires true and predicted gaps of at least 0.1.

| Held metric | Final-Chart | Final-Ambient | K1-L1 (recipe) |
| --- | ---: | ---: | ---: |
| Relative Q median / p95 / p99 | .25775 / .54625 / .62734 | **.09344 / .17836 / .19712** | .14817 / .35931 / .71903 |
| Relative Q ≤ .05, of 19,516 | 310 | **4,036** | 1,002 |
| Major width MAE / bias | .04624 / −.04276 | **.01776 / −.00632** | .02906 / −.02276 |
| Minor width MAE / bias | .01843 / +.01170 | **.00815** / +.00300 | .00896 / −.00162 |
| Minor-width positive-error tail, p95 of signed error | .05132 | .01465 | .01321 |
| Median predicted gap | .35521 | .45828 | .44132 |
| Eligible orientation count | 16,019 | 18,426 | 18,968 |
| Common-eligible orientation median / p95 | 9.69° / 44.64° | **0.87° / 2.78°** | |
| Own-eligible orientation median / p95 | 9.81° / 46.29° | 0.95° / 3.18° | 3.68° / 17.37° |
| Base-color / metallicity MAE | .00761 / .02989 | **.00403 / .02117** | .00428 / .02329 |
| Native directional L1 held RGB RMSE | .001944 | .000987 | unavailable |

The matched orientation comparison uses 15,647 common eligible rows. K1's archived angle summary uses its own eligibility mask and serves as a recipe description. Ambient lowers both width MAEs and reduces the opposing width biases that attenuated Chart's anisotropy. Its median held absolute log-width-ratio error is .0511 versus .1493 for Chart. The endpoint has zero major-width ceiling and minor-width floor hits for both matched fields.

Ambient's relative Q median is lower in all five held cameras, ranging from .0783 to .1021 versus Chart's .2327 to .3139. On the 548 near-isotropic rows, Ambient reduces Q p95 from .2083 to .1315 and p99 from .7434 to .1486. Predicted median gap drops from .1445 to .0248 on that cohort, whose true gaps are below .1. Among 2,657 rows with fitting coverage and no nearby fitting highlight, Q p95 drops from .6068 to .1610. Among the 1,953 own-view highlight rows it drops from .5428 to .1724, and among 66 grazing rows from .5070 to .1853. Only five held rows have fewer than two nearby fitting cameras, so these data offer little evidence for recovery under sparse spatial coverage. The highlight cohort uses true L1 specular luminance, fixed before examining predictions. [Per-camera and cohort distributions](summary.json)

## Trajectories and held rendering

Both arms start with held median Q error 1.491 and median predicted gap .053. Ambient reaches median Q .330 at 2k and .094 at 4k, then changes modestly through .093 at 10k. Chart changes from .392 at 2k to .363 at 4k and .258 at 10k. At 4k Ambient's p95 is .189 versus Chart's .576. Chart's p99 increases from .610 at 2k to .633 at 6k while held RGB RMSE declines from .00268 to .00205. Ambient's p99 declines from .550 to .197 over 2k–10k. The endpoint remains 10k for all results. In the final 100 fitting steps the mean RGB loss above the Charbonnier floor is .000211 for Chart and .0000876 for Ambient. At 10k the native fitting/validation/held RGB RMSE is .001927/.001919/.001944 for Chart and .000989/.000894/.000987 for Ambient. [Optimization trajectories](trajectories.pdf)

The independent FP64 evaluations use 19,516 common foreground observations from cameras 11, 105, 114, 17 and 76. The 330 other oracle foreground observations remain explicitly undefined, yielding 98.34% evaluated foreground coverage. L1 is a fitting light for the matched pair and K1-L1/L01, and unseen for K1-L0. The +90° Y rotation of the broad Bell environment is unseen for all five fields.

| Recovered field | L1 RMSE, RGB / diffuse / specular (×10⁻³) | L1 RGB relative L2 | Unseen RMSE, RGB / diffuse / specular (×10⁻³) | Unseen RGB relative L2 |
| --- | ---: | ---: | ---: | ---: |
| Final-Chart | 1.905 / 1.059 / 2.044 | 3.742% | 1.235 / 1.314 / 1.916 | 2.165% |
| Final-Ambient | **.795 / .915 / 1.056** | **1.562%** | **.768 / 1.119** / 1.426 | **1.345%** |
| K1-L0 | 3.157 / 1.061 / 3.231 | 6.201% | 1.391 / 1.242 / 1.531 | 2.438% |
| K1-L1 | 1.260 / 1.002 / 1.452 | 2.474% | .798 / 1.218 / **1.345** | 1.399% |
| K1-L01 | 2.523 / 1.042 / 2.573 | 4.956% | 1.195 / 1.258 / 1.440 | 2.094% |

Ambient improves independent RGB RMSE over Chart on every camera under both lights. The unseen total RGB difference relative to K1-L1 is smaller at 3.8%. K1-L1 retains lower unseen specular RMSE and lower unseen RGB RMSE on camera 17. Ambient's total RGB RMSE is below each component RMSE under both lights. This indicates opposing components in the aggregate residual. The archived K1-L1 native RMSE of .000753 evaluates the broad L0 light. K1-L1’s independent directional L1 RMSE is .001260. The native directional ranking covers the two Final fields. The archived JSON numbers and independent figures retain their original values. The results associate better Q, width and orientation recovery with better relighting in this matched pair. They do not isolate the effect of any individual physical parameter. [Gate 15 metric definitions](../../publication_gate15/complete-v2/RESULTS.md) · [Held-light comparison](held-lights.pdf) · [Camera 11 image and error panels](camera-11-held-comparison.pdf)

The camera 11 figure uses the first held camera in the frozen inventory, the same support and crop for all panels, a standard sRGB display transfer without exposure adjustment, and a shared 0–.008 scale for per-pixel linear RGB RMSE. Gray indicates pixels outside evaluated support. All numerical scores use linear values without display clipping.

## Numerical and execution verification

- The actual FP32 maps at all six states in each arm reproduce the corrected audit against the independent FP64 reference. Worst observed maximum absolute RGB difference is `1.46936e-5` and worst relative L2 is `1.66456e-6`, within `2e-5` and `2e-6`. The v1 FP32-pair stop remains a separate failed record. [v1 failure](../failure-v1/RESULTS.md) · [Corrected saved-map replay](../preparation-v2/illumination-audit-replay.json)
- Initial world Q agrees to `1.67e-16` and observed RGB components and scalar predictions agree exactly. The 24-point native L1 gate passes for both with .00977 pooled relative L2 and zero component failures. Sampling, Gaussian and photometric-index files match byte for byte. Each arm made 5,120,000 fitting exposures over 483,062 fitting rows, or 10.60 effective passes. Validation uses 4,091 rows. Both histories retained six saved states, five owned CPU checkpoint roundtrips, frozen known L1, zero indirect contribution and zero learned-light optimizer parameters or updates. Orientation replay covers 6,080,028 observations with zero conditioned cases and maximum angle difference `1.42e-14°`.
- Independent 256² and 512² quadrature converged for all evaluated roles, components and cameras without refinement. Maximum per-view component absolute/grid-relative differences were `8.67e-4`/`8.16e-4` for L1 and `5.75e-4`/`8.01e-4` for the third light, within .003/.002. The pooled two-grid RMSE of the RGB error is `4.85e-7` and `1.13e-6` for Ambient and Chart under L1, and `2.64e-7` and `6.16e-7` under the third light. These are resolution-change witnesses rather than certified integration error bounds. [Held numerical receipt](held-receipt.json)
- Native elapsed time was 1,520 s for Chart, 1,522 s for Ambient and 901 s for independent held evaluation. Each training arm recorded 60,962 shader calls, 45,221,265,408 shadow slots and 30 component reverse sweeps. Held rendering recorded 12,790,005,760 shadow directions, the same number of environment directions and 51,160,023,040 BRDF point-directions. Each native phase exited 0 and its container absence was recorded. All three frozen offline phase verifiers were replayed successfully. [Execution artifact manifest](artifact-manifest.json)

## Method decision

The matched result supports carrying Ambient forward under informative illumination. The physical gain is large alongside comparable measured compute, and extends the prior matched Bell and Donut evidence. This run covers one seed, one scene, known L1 and oracle geometry on oracle-assisted support. Generalization to recovered geometry, unknown light and sparse spatial coverage remains open. K1-L1 retains a distinct role as a strong full-recipe reference.

The smallest follow-up is one matched-budget information-aware update rule against the archived Ambient-L1 control. Freeze the renderer, objective, initialization, light and exposure stream. Estimate scaled tensor and color/metal Jacobians at current predicted materials on a fixed fitting-only probe stream. Use one damped nuisance-projected update with bounded gains and report its extra cost. Keep the 10k endpoint, the Q tail and held-view metrics fixed. Treat the current held views and third-light results as development evidence when designing the intervention, with independent confirmation reserved for a separate scene or acquisition. Gate 15's mixed-light conditioning and neural recovery differed in rank, so a larger local minimum singular value alone is an inadequate success criterion. [Prospective method protocol](../../../protocols/BELL_TENSOR_DIRECTIONAL_GATE16_V1.md) · [Gate 15 findings](../../publication_gate15/complete-v2/RESULTS.md)
