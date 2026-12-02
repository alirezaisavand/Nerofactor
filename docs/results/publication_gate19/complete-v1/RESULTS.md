# Gate 19 · Geometry × anisotropic representation

**PROCEED.** Final-Ambient retained its physical-material advantage over Final-Chart on authenticated O1 geometry. On the same held observations, O1 raised the extreme physical-error tails and narrowed the RGB advantage. Keep Final-Ambient as the primary candidate, Final-Chart as the matched control and K1 as a strong project recipe.

## Comparison and provenance

Both new O1 histories completed 10,000 updates at seed 6033. The archived Gate 16 Oracle histories supply the two controls. All four used the same original Oracle L1 RGB targets, chart/ambient matching policy, optimizer and fixed evaluation cadence. The verifier matched actual photometric indices, ordinary and Gaussian proposal ledgers, and learning-rate traces to the archived controls. Within O1, initial shared weights, scalar outputs and sampled RGB components agreed exactly, with a maximum world-Q difference of (1.67\times10^{-16}). Across geometries, the shared weights and normal-dependent initialization rule were preserved. The O1 fitting shader used O1 positions, normals and independently traced incident visibility. Both arms passed isolated randomized diffuse compatibility, illumination and checkpoint roundtrip gates. [Frozen protocol](../../../protocols/BELL_GEOMETRY_TENSOR_GATE19_V1.md) · [Oracle controls](../../publication_gate16/complete-v2/RESULTS.md)

O1 is the authenticated perfect-synthetic-mask-assisted derivative trained under the original broad illumination. Gate 19 fits materials under directional L1. The common correspondence restriction uses the oracle geometry, so the experiment isolates sensitivity under controlled correspondence and known illumination. The result applies to Bell at one seed on this support. Under the earlier broad-light Gate 13 K1 recipe, O1 had zero eligible held orientation estimates at 10k. Gate 19 preserves high Ambient eligibility under directional L1, with a different recipe and illumination. This comparison cannot attribute the difference to either change alone. [Gate 13](../../publication_gate13/complete-v3/RESULTS.md)

## Physical recovery at 10,000 updates

All rows use the same 19,516 held observations. The receiving reference evaluates the analytic field at each geometry's material coordinates and normal. The source reference transports recovered tensors into the corresponding Oracle tangent plane. Width biases are predicted minus true. Gap is the median normalized anisotropy gap.

| Arm | Receiving Q median / p95 / p99 | Source Q median / p95 / p99 | Receiving major / minor MAE | Receiving major / minor bias | Gap | Receiving albedo / metal MAE |
| --- | --- | --- | --- | --- | ---: | --- |
| Chart Oracle | .25775 / .54626 / .62734 | .25775 / .54626 / .62734 | .04624 / .01843 | −.04276 / +.01170 | .3552 | .00761 / .02989 |
| Ambient Oracle | .09344 / .17836 / .19712 | .09344 / .17836 / .19712 | .01776 / .00815 | −.00632 / +.00300 | .4583 | .00403 / .02117 |
| Chart O1 | .25956 / .55219 / .66155 | .25574 / .55438 / .66428 | .04367 / .02083 | −.03872 / +.01839 | .3409 | .01005 / .03512 |
| Ambient O1 | .09027 / .17608 / .19883 | .09345 / .18999 / .23466 | .01678 / .01006 | −.00261 / +.00679 | .4522 | .00642 / .02522 |

Ambient reduced source Q median by 63.7% on Oracle and 63.5% on O1. Relative to Oracle, O1 changed source Q median by −.00201 for Chart and +.000008 for Ambient, but increased source p99 by .03694 and .03753. The median geometry–representation interaction, defined as the Ambient-minus-Chart difference on O1 minus that on Oracle, was +.00202 in relative Q units. The same interaction was +.00350 at p95 and +.00060 at p99. O1 raised minor-width positive bias and both scalar-material MAEs in both representations. Ambient's smaller major-width error on O1 coexists with greater source Q tail error. Neither representation reached the frozen width saturation cutoffs. The relative difference between the receiving truth and the transported source truth itself had median .01669, p95 .07041 and p99 .18521 on O1. [All split and checkpoint metrics](trajectory.csv) · [Camera 11 physical error maps](camera-11-material-errors.pdf)

| Orientation comparison | Source common eligible | Chart or Oracle median / p95 | Ambient or O1 median / p95 |
| --- | ---: | --- | --- |
| Oracle, Chart vs Ambient | 15,647 | 9.69° / 44.64° | 0.87° / 2.78° |
| O1, Chart vs Ambient | 15,613 | 10.06° / 48.75° | 1.06° / 4.08° |
| Chart, Oracle vs O1 | 15,483 | 9.70° / 45.89° | 9.77° / 45.68° |
| Ambient, Oracle vs O1 | 18,385 | 0.95° / 3.15° | 1.22° / 5.07° |

Individual receiving/source eligibility was 16,019/16,019 and 18,426/18,426 on Oracle, and 15,910/15,924 and 18,442/18,440 on O1, in Chart/Ambient order. On O1's 15,615 common receiving rows, Chart's orientation median/p95 was 10.17°/48.63° versus Ambient's 1.01°/2.87°. The four-arm common orientation counts were 15,157 in each frame. [Orientation and effects](coverage-and-effects.json)

## Training and difficult regions

Native fitting/validation/held RGB RMSE in units of (10^{-3}) was **1.927 / 1.919 / 1.944** for Chart Oracle, **.989 / .894 / .987** for Ambient Oracle, **3.485 / 3.313 / 3.435** for Chart O1 and **3.148 / 2.967 / 3.042** for Ambient O1. The 500-update mean photometric loss above the original Charbonnier floor of (\sqrt{.001}) fell from .00948 to .000089 for Ambient Oracle and from .00965 to .000464 for Ambient O1. Ambient O1 trailed Chart O1 on source Q median at 2k (.391 vs .375), then led by 4k (.099 vs .379). Its median changed little after 6k, while the extreme errors persisted. The fixed endpoint is the primary comparison. [Q trajectories](geometry-recovery.pdf) · [Loss windows](training-loss.csv)

| Held cohort | Observations | Chart O1 source Q p95 | Ambient O1 source Q p95 |
| --- | ---: | ---: | ---: |
| All | 19,516 | .554 | .190 |
| Near-isotropic truth | 548 | .181 | .130 |
| Grazing | 66 | .532 | .181 |
| Normal discrepancy over 15° | 272 | .691 | .380 |
| Displacement over .01 scene units | 771 | .430 | .185 |
| Fitting coverage without nearby highlight | 2,657 | .608 | .180 |

On the 548 near-isotropic truth rows, the median predicted gap on O1 was .134 for Chart and .026 for Ambient, compared with .144/.025 on Oracle. This separates Chart's spurious anisotropy in this cohort from its lower gap over the full held set. The large-normal-error cohort has Ambient receiving Q p95 .161 versus source Q p95 .380. Common support has median normal difference 2.31° and p95 7.56°, and median positional difference .00197 and p95 .00900 scene units. For Ambient O1, descriptive Pearson correlations of per-observation L1/third joint RGB error were .628/.644 with normal error, .479/.523 with incident visibility disagreement and .039/−.002 with position displacement. Ambient O1 joint RGB RMSE rose to .01330/.01214 on that large-normal-error cohort and to .00390/.00414 on fitting-covered rows without nearby highlights, under L1/third respectively. The incident disagreement fraction uses the archived matched-direction visibility witness and had median 1.15%, p95 3.21%. These covariates coexist. The correlations do not isolate what caused the image residual. Only one held observation had zero nearby fitting views, four had one, and none were in the predeclared near-open-boundary cohort, which limits conclusions for those regions. [All fixed cohorts](held-cohorts.csv) · [Per-camera physical metrics](held-physical-by-camera.csv) · [Associations and denominators](coverage-and-effects.json)

## Independent held-view rendering and relighting

The third light is the previously reserved +90° Y rotation of the broad Bell environment. L1 is held-view reconstruction under the fitting illumination. All six roles used the frozen independent Kurt integration, fixed linear radiometry and geometry-specific visibility. The table reports RGB / diffuse / specular RMSE in units of (10^{-3}) on common foreground.

| Contrast | L1 | Unseen third light |
| --- | --- | --- |
| True O1 vs true Oracle | 2.937 / .984 / 2.654 | 2.421 / 1.346 / 1.495 |
| Chart Oracle vs true Oracle | 1.905 / 1.059 / 2.044 | 1.235 / 1.314 / 1.917 |
| Ambient Oracle vs true Oracle | .795 / .915 / 1.056 | .768 / 1.119 / 1.426 |
| Chart O1 vs true O1 | 2.015 / 1.081 / 2.237 | 1.439 / 1.372 / 2.200 |
| Ambient O1 vs true O1 | 1.012 / .933 / 1.316 | 1.006 / 1.201 / 1.722 |
| Chart O1 vs true Oracle | 3.410 / 1.440 / 3.297 | 2.745 / 1.896 / 2.652 |
| Ambient O1 vs true Oracle | 2.984 / 1.324 / 2.828 | 2.570 / 1.781 / 2.279 |

Against true Oracle, Ambient's RGB RMSE reduction relative to Chart narrowed from 58.2% on Oracle to 12.5% on O1 under L1 and from 37.8% to 6.4% under the third light. The RMSE interaction was +.684 and +.293 in units of (10^{-3}), respectively. When each method is scored against the true field on its own geometry, those interactions shrink to +.107 and +.035. The joint and within-geometry contrasts capture different effects. Across learned conditions, the diffuse/specular residual cross term against true Oracle was negative, indicating partial component cancellation. Geometry and within-geometry material residuals also interact. Ambient O1 has a smaller local RGB squared error than true O1 at 7,773 L1 pixels and 7,049 third-light pixels, out of 19,516. The negative geometry–material cross terms offset part of the material residual, while pooled joint RMSE remains higher than true O1 under both lights. The true O1 discrepancy describes fixed-material rendering and cannot bound the residual an optimizer could attain. [Unseen-light RGB](camera-11-unseen.pdf) · [Common-support error maps](camera-11-o1-errors.pdf) · [Local residual interactions](local-compensation.json)

The full held raster contains 81,920 pixels, with 19,516 common evaluated foreground pixels and 62,058 shared background pixels. O1 misses 32 Oracle foreground pixels and adds 16. Across geometry comparisons, the remaining 346 pixels are excluded from jointly known support. Reasons include 232 distance failures, 146 normal failures and zero facing failures, with overlap between reasons. Oracle/O1 independently have 330/314 undefined foreground pixels. Full-raster known-support RMSE uses its explicit support denominator. For Ambient O1 versus true Oracle it is 1.459/1.257 in units of (10^{-3}) under L1/third over 81,574 pixels. The per-camera tables preserve mask counts and denominators. The hash-bound run arrays preserve the masks. [Per-camera, cohort and component scores](held-contrasts.csv) · [Coverage](coverage-and-effects.json)

## Numerical verification and cost

The new histories, O1 compatibility reference and independent held phase exited successfully with verified cleanup. The 24-pixel O1 compatibility probe had zero failed native components and pooled relative L2 .00424 in both arms. Its empirical standard error L2 was .00160 with limit .01707. The worst absolute/relative coarse–fine differences in the new independent phases were .0001244/.0004743 for the compatibility reference, .0006668/.0007221 for held L1 and .0002411/.0003778 for the held third light. No adaptive refinement was required. The largest pooled coarse–fine RGB difference of the joint residuals was (2.45\times10^{-5}) on L1 and (9.48\times10^{-6}) on the third light. The grid-pair changes quantify numerical sensitivity of the pooled contrasts. Individual pixels can deviate more.

Each new history had 5,120,000 common fitting exposures over 483,062 distinct observations from 122 cameras, about 10.60 passes. Camera 58 supplied 4,091 validation observations. Chart O1 and Ambient O1 took 1,679.1 and 1,633.4 seconds, respectively, including native evaluation and writes. Both used 60,962 shader calls, 45,221,265,408 shadow-ray slots, 30 loss-component reverse sweeps and two tensor admission reverse sweeps. The separate compatibility reference and held evaluation took 4.2 and 733.5 seconds. Native phase time totaled 67.5 minutes, excluding host verification. Peak observed storage was 2.19/2.23 GB with eight reconciliations per arm. The models had 1,485,584 and 1,486,100 trainable parameters, a difference of 0.035%. [Run manifest](run-analysis-manifest.json) · [Package manifest](publication-manifest.json)

The independent CPU replay passed the frozen verifier. It checked 12,160,056 angles and used the existing director-dot check on 31,618 near-endpoint cases. The maximum conditioned dot difference was \(4.44\times10^{-16}\). Common eligibility and other discrete outputs agreed, and the published tables use the original run summaries and archived angles. The largest floating-point summary difference was \(1.41\times10^{-6}\) for a near-isotropic Chart gap p99. [Offline replay](offline-replay.json)

## Publication decision

Carry Final-Ambient forward on controlled reconstructed geometry. Its physical gains survive the geometry change in this known-light study, while the narrowed RGB gain shows why physical metrics and independent relighting both matter. The most direct next test is a matched known-versus-learned illumination run with fixed Bell geometry, using the existing known-light Ambient history and the strongest compatible D2 learned-light setup. Keep the main exposure budget and relighting comparison fixed, and report lighting-scale ambiguity separately. Follow with anisotropy-aware geometry and a same-acquisition practical reconstruction. Published-method comparisons and realistic objects remain separate publication requirements.
