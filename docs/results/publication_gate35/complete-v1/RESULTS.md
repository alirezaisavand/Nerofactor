# Gate 35 · Bear stability strength and curvature at 150k

**The batch completed and passed verification. Neither intervention recovered the tray recess.** Raising stability from 3 to 10 improved typical body depth and held silhouette coverage, while increasing tray-recess bias and floor-relief error. Removing curvature from the objective improved body depth and coverage more strongly, with little change in the filled tray. The matched evidence does not motivate combining the interventions as a tray-recovery recipe. [Frozen protocol](../../../protocols/BEAR_GEOMETRY_REGULARIZATION_GATE35_V1.md) · [Full numerical results](analysis.json.gz)

A is the authenticated Gate 34 original-normalization control. C changes only the stability coefficient from 3 to 10. D keeps stability at 3 and multiplies the native curvature term by zero, retaining the curvature forward and random draws. All use combined opacity supervision, initial mask .1, seed 6033, the original absolute schedules and the 300k learning-rate horizon, with termination at 150k. B and the Gate 31 300k model are contextual comparisons. Distances use normalized scan coordinates. [Gate 34 results](../../publication_gate34/complete-v3/RESULTS.md)

## Tray geometry

The scan has a signed recess of **+.07729**. All three reconstructions have a negative signed recess, meaning the fitted floor median is above the fitted rim median under the fixed vertical first-hit measure. C increases the recess bias by **.00560** (6.0%). D reduces it by **.00017** (0.18%), with nearly identical tray shape in the profiles. [X sections](tray-x-sections.pdf) · [Y sections](tray-y-sections.pdf) · [Held normal maps](held-normals.pdf)

| Pair and metric | A on that pair's support | Treatment on the same support |
| --- | ---: | ---: |
| A–C signed recess | −.01640 | −.02200 |
| A–C absolute recess bias | .09369 | .09930 |
| A–C inner-wall height error, median / p95 | .02313 / .05558 | .01991 / .05681 |
| A–C inner-wall inclination error, median / p95 | 69.22° / 79.00° | 65.84° / 75.16° |
| A–C floor absolute relief, p95 | .00004208 | .00150083 |
| A–C floor absolute relief error, p95 | .00099920 | .00156935 |
| A–D signed recess | −.01640 | −.01623 |
| A–D absolute recess bias | .09369 | .09352 |
| A–D inner-wall height error, median / p95 | .02156 / .05550 | .02290 / .05619 |
| A–D inner-wall inclination error, median / p95 | 68.96° / 78.94° | 69.14° / 78.25° |
| A–D floor absolute relief, p95 | .00004208 | .00004360 |
| A–D floor absolute relief error, p95 | .00099920 | .00099508 |

Both pairs retain all 7,720 scan floor points and all 6,322 relief stencils. A–C retains 1,665 of 1,667 rim points and 525 of 757 wall points. A–D retains 1,667 rim points and 538 walls. A and C's own-profile wall measures match their paired values. D has 559 wall hits on its own support, with median/p95 height error .02038/.05576 and inclination error 68.64°/78.20°. The own-support wall median and shared-support wall median therefore give different rankings against A. Own-support signed recess and relief values round to the paired results above.

The scan's p95 absolute relief is .00099059. C exceeds that amplitude at 366 stencil centers, all in a narrow strip at scan x .038–.062. Its signed relief has Pearson correlation .012 with the scan and RMSE .000704, versus −.010 and .000374 for A. The strip is visible in the normal and relief maps while the scan's repeated floor ridges remain absent. D retains only 4.4% of the scan's p95 amplitude, with correlation −.016 and RMSE .000374. The amplitudes and error maps support a localized artifact interpretation for C, with no evidence that its added relief reproduces the measured texture. [Floor-relief maps](tray-floor-relief.pdf) · [Spatial relief summary](floor-relief-summary.json)

## Coverage, body accuracy and tails

The ten held cameras contain 351,630 scan foreground positions out of 1,966,080 raster slots. A–C shares 339,203 hits (96.47%), of which 337,282 are signed-normal eligible. A–D shares 339,821 hits (96.64%), with 337,900 normal-eligible. The A/C/D/Gate 31 intersection retains 338,799 hits and 336,878 eligible normals. The supplemental held-error visualization uses the A/C/D intersection. The tabulated primary contrasts each use their own pair's intersection. [Held coverage](held-support.pdf) · [Held errors](held-errors.pdf) · [Regional distributions and denominators](held-regional-geometry.csv)

| Own-support measure | A | C | D |
| --- | ---: | ---: | ---: |
| Held silhouette IoU | .95335 | .95719 | .96250 |
| Held precision / recall | .98445 / .96793 | .98556 / .97080 | .98475 / .97707 |
| Held missing / excess | 11,277 / 5,376 | 10,268 / 5,001 | 8,064 / 5,321 |
| Held whole depth error, median / p95 | .00773 / .15611 | .00625 / .16213 | .00496 / .15705 |
| Held whole signed-normal error, median / p95 | 5.00° / 79.13° | 5.48° / 81.93° | 4.46° / 78.22° |
| Candidate to scan distance, median / p95 | .00485 / .07997 | .00389 / .08167 | .00340 / .08073 |
| Scan to candidate distance, median / p95 | .00444 / .02632 | .00331 / .03050 | .00284 / .03302 |
| Symmetric mean L1 distance | .01081 | .01118 | .01111 |
| Surface F-score at .005 / .010 / .020 | .5422 / .7172 / .8471 | .5969 / .7121 / .8168 | .6100 / .7085 / .8033 |

The bidirectional distance distributions use 250,000 area samples per direction per mesh. Both treatments improve medians and the tight F-score. A retains the lower symmetric mean, smaller completeness tail and higher F-scores at .010 and .020. D reduces held missing hits by 3,213 while increasing the scan-to-candidate p95 by .00671. The metrics measure different spatial populations. Each 512³ extraction passed SDF and signed-orientation checks. A, C and D each have one closed component, with 233,176, 237,204 and 235,784 faces, respectively, and zero open, nonmanifold or inconsistently wound edges.

| Held region | A–C common / normal-eligible | A → C depth median / p95 | A → C signed normals median / p95 | A–D common / normal-eligible | A → D depth median / p95 | A → D signed normals median / p95 |
| --- | ---: | --- | --- | ---: | --- | --- |
| Whole | 339,203 / 337,282 | .00772/.15621 → .00620/.16229 | 4.98°/79.17° → 5.46°/82.04° | 339,821 / 337,900 | .00773/.15615 → .00491/.15735 | 4.99°/79.14° → 4.44°/78.43° |
| Body | 195,442 / 193,926 | .00511/.01885 → .00346/.01448 | 3.60°/17.30° → 3.26°/16.50° | 195,630 / 194,114 | .00511/.01887 → .00255/.01244 | 3.61°/17.37° → 3.09°/14.26° |
| Floor | 63,071 / 63,071 | .12486/.17601 → .13212/.18764 | 3.70°/26.36° → 6.75°/29.13° | 63,071 / 63,071 | .12486/.17601 → .12598/.17901 | 3.70°/26.36° → 3.70°/26.29° |
| Inner walls | 18,657 / 18,615 | .03301/.10464 → .03014/.11304 | 83.20°/94.56° → 85.58°/98.07° | 18,772 / 18,730 | .03255/.10442 → .03417/.10571 | 83.07°/94.55° → 82.43°/94.59° |
| Rim | 14,397 / 14,397 | .00836/.01504 → .01073/.01835 | 18.52°/57.09° → 20.60°/59.42° | 14,473 / 14,473 | .00838/.01514 → .00722/.01439 | 18.63°/57.08° → 19.96°/57.77° |

All 63,071 floor depth errors exceed .02 in each arm. Their signed medians are positive, placing the estimated floor too close to the held cameras. C adds 739 floor normal errors above 45° compared with zero in A and D. D improves rim depth while worsening the rim normal median. B's contextual recess is −.01512 and IoU .95737. Gate 31's contextual recess is −.01945 and IoU .95972 at 300k, with a different initial mask schedule. Both retain the dominant tray defect. Final camera-49 PSNR/SSIM is 18.325/.5235 for A, 18.204/.5248 for C and 18.303/.5211 for D. The scientific ranking uses the scan measures. [Validation trajectories](validation-trajectories.pdf)

## Stability and early optimization

| First-1k inner stability measure | A | C | D |
| --- | ---: | ---: | ---: |
| Positive samples / radial candidates | 39 / 69,910 | 71 / 78,858 | 27 / 59,808 |
| Active updates / 1,000 | 12 | 5 | 5 |
| First–last active iteration, zero-based | 551–893 | 551–923 | 540–830 |
| Longest consecutive activation | 3 | 2 | 1 |
| Positive updates in the below-switch mean-hinge branch | 3 | 0 | 3 |
| Maximum point hinge | .01036 | .01263 | .00302 |
| Maximum unweighted / weighted reduction | .007491 / .011307 | .000971 / .000572 | .002882 / .004622 |

The outer term has zero positive hinges in all arms across 7,314,005, 7,313,300 and 7,309,918 radial candidates. A and C have identical captured SDF arrays through 500 and the same four positive inner samples at first activation, iteration 551. Their weighted reductions at that iteration are .00015210 and .00050700, consistent with the analytical factor 10/3 on the same raw hinge. The realized histories then differ. C's violations cluster into fewer updates with more positive samples and a larger peak point hinge. C stays above the normalization switch whenever active, giving a roughly 20-fold lower peak weighted reduction than A. This measures the realized reductions and branch, independent of the nominal coefficient ratio. [Stability counts](stability-summary.json) · [Regularization trajectories](regularization-trajectories.pdf)

At iteration 749, A's positive point hinge is .000367 and the mean is 7.49e-6, placing it in the small-denominator branch. The shared-SDF inner gradient is 132.2 raw and 199.5 weighted, versus weighted RGB .355 and Eikonal .261. The mask–stability cosine is −.420. A's total shared-SDF gradient norm is 199.55, versus .515 for C and .496 for D, which have no active hinge on that update. C's aggregate weighted mask norm is .313 and its weighted RGB/Eikonal norms are .414/.188. The corresponding D norms are .430 and .409/.208. None of C's or D's eight fixed gradient probes lands on an active stability update. Their activation ledgers cover all 1,000 updates. The peak gradient at each unprobed violation remains unmeasured.

At 749, shared-SDF Adam first/second moment norms are 19.914/1.374 for A, .0844/.00361 for C and .196/7.690 for D. At 999 the second moment norms remain 1.093, .00596 and 6.051. D thus has a large recorded second moment despite no active stability gradient on the selected probe steps. The snapshots and probe data show trajectory differences. They do not identify which unprobed updates generated those moments or establish the effect of the moment changes on the tray.

At 750, the fixed 64³ grids have 4,409, 2,225 and 2,645 negative nodes, respectively. At 1k the counts are 2,586, 2,139 and 2,500. Relative to A, 465 and 200 node signs differ at 1k in C and D. The fitting-panel background median foreground-opacity is .00318, .00217 and .00265. These coarse descriptors capture early shape evolution. The final surfaces were scored independently at 512³.

## Curvature activity

The measured tangent-offset median stays close to 8.65e-5 across the 11 probes (range 8.63e-5–8.68e-5), and p95 stays near 9.99e-5. The largest captured displacement is 1.00038e-4. Nearly all saturated dots are above the upper clamp, with zero below the lower clamp. Across the eight early probes, 1,395/393,093 samples (0.355%) in C and 1,351/393,266 (0.344%) in D are locally gradient-eligible. Near-surface points use the frozen `abs(SDF) <= .01` proxy. They make up about 2.1% of early samples. Across the late probes, near-surface eligibility rises to 1,642/10,270 in C and 1,344/9,470 in D, versus 3,715/131,298 and 3,247/131,171 off-surface. Most eligible samples in absolute count are still off-surface. Dot-path eligibility is a local derivative property. The parameter-gradient measurements also reflect Jacobians, weighting and cancellation.

| Arm, completed boundary | Eligible / all | Near samples (eligible) | Off samples (eligible) | Raw curvature gradient | Weighted curvature / RGB / Eikonal gradients | Curvature cosine with RGB / Eikonal |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| C 15k | 620 / 47,738 | 797 (31) | 46,941 (589) | 4.06e-5 | 4.06e-8 / .119 / .170 | −.006 / −.016 |
| C 50k | 2,042 / 45,968 | 4,590 (767) | 41,378 (1,275) | 5.79e-4 | 5.79e-7 / .322 / .0108 | .093 / .021 |
| C 150k | 2,695 / 47,862 | 4,883 (844) | 42,979 (1,851) | 2.86e-3 | 2.86e-6 / .470 / .00596 | −.005 / .128 |
| D 15k | 489 / 47,767 | 783 (41) | 46,984 (448) | 5.52e-5 | 0 / .154 / .165 | −.003 / −.050 |
| D 50k | 1,945 / 45,949 | 4,443 (690) | 41,506 (1,255) | 1.01e-3 | 0 / .581 / .0107 | −.033 / .162 |
| D 150k | 2,157 / 46,925 | 4,244 (613) | 42,681 (1,544) | 1.17e-3 | 0 / .193 / .00404 | −.031 / .141 |

C's raw curvature loss rises from .000456 to .000493 across the late probes. Its optimized loss remains about 4.6e-7–4.9e-7. D's raw loss is .000456–.000481 and its weighted loss is zero. C's early weighted curvature gradients span 7.61e-9–1.58e-7. At 150k, the weighted curvature gradient is about 6.1e-6 of RGB's norm and 4.8e-4 of Eikonal's. The weak, mixed direction cosines are descriptive for the sampled steps. For D they refer to the excluded raw curvature derivative, which was kept out of its native gradient-consistency sum. The source of D's eventual body and support changes cannot be diagnosed from these sparse gradient probes alone. [Native C training receipt](strong-train-receipt.json) · [Native D training receipt](zero-train-receipt.json)

## Execution, continuation and research decision

Both native histories completed 150,000 updates and 150 natural validations. Their 1k lifecycle and initial-setting checks passed, and all four native phases, the file verifier and the host exited with code 0. The four owned checkpoint reads covered the fresh 1k and 150k artifacts. Training wall times were 6 h 27 m 39 s and 6 h 26 m 10 s, with 58 s and 57 s for extraction. Each history used 76.8 million fitting rays and 12.288 billion final training sample slots. The added curvature capture used 534,661 and 533,907 native sample slots already present in the forwards, nine late reverse sweeps per arm and eight extra early counterfactual sweeps in D. Offline work used 5,898,240 held rays, 89,610 profile rays and one million new distance queries. The publication plots were regenerated from the saved captures to order coarse snapshots numerically and improve cross-section labels. The original verifier plots retain their identities. [Execution manifest](execution-manifest.json) · [Verification](verification.json)

Both arms match A's initial training-prefix hash and first shuffle RNG states. Their second shuffle RNG states differ. The final composed vector on the same 67,633,152-slot pool matches A at one slot for C and zero for D. Both 149k and 150k checkpoint and state hashes, RNG arrays, permutation bijections, cursors and 149,001 native successor witnesses were verified without deserializing historical checkpoints. Exact restoration is untested. These one-seed results measure each programmed intervention with its realized native sampling. They leave effects under a forced identical late ray order and at the full 300k horizon unresolved. [Continuation verification](continuation-verification.json)

1. **Investigate one scale-aware, near-surface curvature control.** The clamp census and weak shared-SDF gradients justify testing whether the intended geometric signal can be measured at a meaningful displacement, with an explicit active-sample denominator. First verify the derivative and scale on analytic surfaces. Carry any later training proposal forward as one matched change with fixed evaluation, a documented ray-order policy and D as the zero-weight reference. Gate 35 gives no evidence that the new term will restore the recess.
2. **Retain stronger continuous stability as a separate, conditional initialization contrast.** C changes branch activation substantially, but worsens the recess. This leaves the researcher's historical stronger-stability observation unresolved. Authentication of the historical successful tray recipe would improve the rationale for another strength or duration comparison. Extending stability supervision tests a different factor and has lower immediate priority.
3. **Defer the combined factorial cell and 300k continuations.** Both interventions would need complementary, scan-aligned improvements to justify a combined tray hypothesis. Longer weak-mask schedules and foreground/background decomposition remain lower-priority isolated controls. An annealed coefficient could be tested after identifying a useful curvature signal. D's better typical body accuracy makes it a useful reference, while its completeness tails argue against adopting it wholesale.
4. **Reserve independent anisotropic confirmation.** Confirm any promising geometry intervention across a second acquisition before transfer claims. Leave Sphere reference authentication pending, reserve Smoothcylinder, and retain the accepted Bear geometry and material endpoints.

No new training, checkpoint deserialization or scientific rendering was used to complete this reporting.
