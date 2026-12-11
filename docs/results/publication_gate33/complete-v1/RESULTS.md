# Bear inner stability normalization · Gate 33 results

**PROCEED to a separately approved 300k normalization comparison.** The single-seed 1k experiment isolates when the reduction first changes and shows a different Adam and geometry trajectory. The treatment gave up coverage while reducing several tray errors on its own visible support. The result leaves final concavity and detail recovery unresolved. Gate 31 remains the accepted geometry reference, with both completed Bear material endpoints preserved. [Frozen protocol](../../../protocols/BEAR_INNER_STABILITY_GATE33_V1.md) · [Full-endpoint proposal](FULL_ENDPOINT.md)

## When the trajectories diverged

This comparison holds the initial mask at .1, the initial stability coefficient at 3 and the schedules, seed, observations, ray order, renderer and Adam fixed. The control retained the legacy inner divisor. The treatment used constant 1.001 in native precision. The verifier matched the starting state, ray-prefix and fitting-panel fingerprints, initial grid and opacity arrays, and effective trainer, renderer, shader and optimizer settings. No original checkpoint was deserialized. Control scan scores come from the verified Gate 32 V3 run.

- The raw 64³ SDF and the fixed fitting opacity arrays are byte-identical at 0, 100, 250 and 500 completed updates. All fixed gradient measurements agree through pre-update iteration 500. The first positive inner hinge is at iteration 551, with an above-threshold mean and equal losses in both arms.
- The first observed difference is the weighted inner loss at pre-update **724**. Both ledgers show one violation of 215 candidates, maximum hinge 2.4312e-4 and mean 1.13079e-6. The original weighted loss was 1.97205e-3 and the continuous weighted loss was 1.97008e-6. The sampled candidate counts first differ at **725**. No dense gradient or grid snapshot is available at those exact updates.
- At 750 completed updates, 2,318 of 262,144 SDF grid nodes differ in sign, with raw SDF RMS difference .08429. At 1k the sign disagreement shrinks to 473 nodes, and the RMS difference is .04546. The first grid difference is therefore observed at 750. [Paired numerical summary](paired-summary.json) · [Raw SDF cross sections](sdf-sections.pdf)

| Inner diagnostic over 1,000 updates | Original | Continuous |
| --- | ---: | ---: |
| Positive updates | 12 | 8 |
| Positive runs and longest run (updates) | 10, 3 | 7, 2 |
| First and last positive iteration | 551, 893 | 551, 923 |
| Above original scalar switch among positive updates | 9/12 | 7/8 |
| Positive below-switch iterations | 724, 749, 893 | 724 |
| Positive samples / accumulated candidates | 39 / 69,910 | 153 / 81,409 |
| Active-update mean hinge, p05 / median / p95 | 2.71e-6 / 3.59e-5 / 2.61e-4 | 5.22e-6 / 7.03e-5 / 2.36e-3 |
| Largest single-sample hinge | .01036 | .01817 |
| Largest weighted inner loss | .01131 | .000478 |

Outer violations were zero in both histories across 7,314,005 original and 7,313,449 continuous candidate observations. The treatment's legacy-switch column classifies its own means with the old predicate. It is a counterfactual classification, and the actual divisor stays 1.001 on every nonempty inner set. Fewer active updates coexisted with more violating points and a larger active-update hinge tail. [Exact intervals, hinge distributions and counters](paired-summary.json)

## Gradient and Adam response

At iteration 749, the original had one positive inner sample among 49 and a mean hinge of 7.49125e-6. The treatment had 105 candidates, all with zero hinge. The stability weight was 1.50942 in both arms. The table reports L2 over the shared SDF parameters. Adam moments and displacement are measured after the corresponding update.

| Fixed probe | Original at 749 | Continuous at 749 | Original at 999 | Continuous at 999 |
| --- | ---: | ---: | ---: | ---: |
| Unweighted inner gradient | 132.181 | 0 | 0 | 0 |
| Weighted inner gradient | 199.517 | 0 | 0 | 0 |
| Weighted combined stability gradient | 199.517 | 0 | 0 | 0 |
| Weighted combined mask gradient | .32819 | .32558 | .23030 | .21966 |
| Weighted RGB gradient | .35489 | .42454 | .75937 | 1.02732 |
| Adam first-moment norm | 19.91392 | .08208 | .13147 | .08150 |
| Adam second-moment norm | 1.37435 | .003413 | 1.09293 | .005779 |
| Actual SDF parameter displacement | .08614 | .01546 | .01324 | .01446 |

On an identical below-threshold graph, the derivative of the weighted hinge reduction is (w/.001) under the legacy branch and (w/1.001) under the continuous branch. That gives a 1,001-fold reduction and a same-graph counterfactual norm of .1993 for the original iteration-749 weighted inner gradient. The measured treatment result was zero because its forward samples had no positive hinge at that iteration after the earlier trajectory divergence. Adam's stateful scaling changes the magnitude and persistence of parameter updates. At 999, with both stability probe gradients zero, the original second-moment norm remained about 189 times the treatment's while the actual step sizes were similar. The eight fixed probes do not measure the gradient at every activation. The all-update ledger measures hinges and losses without extra backward calls. [Gradient and moment trajectories](inner-hinges-and-adam.pdf) · [All eight probes](paired-summary.json)

## Geometry and support

The original negative supported-cell volume increased from .07935 at 500 to .14013 at 750, then fell to .08210 at 1k. The continuous arm was .07935, .06844 and .06610. At 1k both surfaces have one connected component and zero open or nonmanifold edges at 64³. The raw-grid negative nodes are entirely inside the supported sphere at all compared snapshots. The original has 3,160 retained faces at 1k and the treatment 2,932. On 64 fitting foreground and 64 fitting background rays, median foreground accumulation moved from a shared .9322/.00339 at 500 to .9456/.00318 original and .9146/.00217 continuous at 1k. These panels are fixed diagnostics. [Trajectories](initialization-trajectories.pdf) · [SDF sections](sdf-sections.pdf)

On ten frozen held rasters, the scan has 351,630 foreground positions. At 750, the treatment missed 104,707 positions versus 41,056 for the original and had 11,743 excess hits versus 58,555. At 1k the treatment missed 19,657 more positions and had 6,314 fewer excess hits. Pooled silhouette IoU was .72969 original versus .68786 continuous at 1k. Native 1k validation PSNR was 17.657 versus 17.643 dB. Surface symmetric mean L1 was .05294 versus .05311 in the fixed normalized scan frame. The p95 surface distance improved from .16180 to .14641 in the candidate-to-scan direction and from .12334 to .11293 in the scan-to-candidate direction. [Support and region table](geometry-regions.csv)

| Scan region at 1k | Reference rays | Missing, original → continuous | Absolute depth median / p95 | Signed-normal median / p95 (°) |
| --- | ---: | ---: | --- | --- |
| Whole assembly | 351,630 | 84,542 → 104,199 | .0774 / .2877 → .0811 / .2696 | 31.8 / 81.8 → 32.2 / 83.5 |
| Tray floor | 63,071 | 46 → 411 | .1672 / .3178 → .1511 / .2886 | 35.6 / 62.5 → 33.3 / 59.8 |
| Tray inner walls | 20,199 | 12,737 → 14,535 | .0953 / .3602 → .0838 / .2915 | 40.3 / 104.3 → 39.3 / 107.0 |
| Tray rim | 16,262 | 9,601 → 10,826 | .0753 / .1341 → .0751 / .1220 | 61.1 / 105.9 → 62.0 / 107.1 |
| Bear body | 201,427 | 52,691 → 64,192 | .0544 / .1647 → .0632 / .2038 | 25.1 / 62.7 → 27.6 / 63.7 |

Depth and normal statistics use each arm's hits on the fixed scan cohorts. Missing hits remain in support accounting, and reference backfaces are excluded from normal denominators. Among 267,088 original and 247,431 treatment paired hits, absolute depth errors above .02 were 243,327 and 234,866. Signed-normal errors above 45° were 76,044 of 265,346 original eligible rays and 66,490 of 245,848 continuous eligible rays. The table's missing and tail counts are essential context for the narrower treatment support. The floor depth improvement coexists with lower floor recall and a slightly worse floor normal p99 (77.94° → 79.21°). The 64³ grids and 1k horizon do not establish concavity recovery, causality for any one pulse, or cross-object generalization. [All denominators and p99 tails](geometry-regions.csv)

## Execution and next step

The authorized container made exactly 1,000 Adam returns, one owned 1k CPU roundtrip, 64 component reverses, six coarse snapshots and 1,000 detached ledger rows. The host, native and verifier exits were zero, and the container was recorded absent. Native time was 179.79 s, including .90 s of measured ledger logging. Peak allocated CUDA and host RSS were 9.63 and 12.62 GiB. File-only scoring used 11,796,480 raster slots and 3,000,000 distance queries for the new arm, reusing the archived scores. The first static preflight found generated test bytecode in the pinned source directory. The cache was moved aside before the single native launch, and the tracked source and freeze stayed byte-identical. [Execution manifest](execution-manifest.json) · [Native receipt](native-receipt.json) · [Verifier](verification.json)

The researcher reports that stronger stability historically helped eventual tray reconstruction. This remains a priority hypothesis. Gate 33 changed normalization at coefficient 3 and the original cutoff, so it supports a full 300k original-versus-continuous comparison at .1/3. Preserve stronger continuous stability, a longer stability window and foreground/background decomposition as distinct opportunities. Metadata supports a restoration design, but neither accepted prefix has an uninterrupted next-update witness. Recommend fresh matched histories unless exact restoration can be demonstrated in a bounded replay with archived state parity. The next endpoint should prioritize recessed geometry and detail with explicitly matched support. Sphere is pending independent reference authentication and Smoothcylinder remains reserved. [Full-endpoint proposal](FULL_ENDPOINT.md)
