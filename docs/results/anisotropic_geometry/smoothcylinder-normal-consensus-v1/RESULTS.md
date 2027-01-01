# Smoothcylinder multiview normal consensus

**Consensus corrected much of the cap orientation error on matched pixels, but failed the frozen cross-elevation coverage gate.** Retain original T-A as the geometry baseline. Preserve the single-view StableNormal failure. This CPU screen did not admit a guided run.

## Frozen comparison

The construction reused all 89 fitting predictions and used the authenticated 50k shared-policy T-A mesh for first-hit correspondences and visibility. Donor normals came from the archived predictions, with the receiving view excluded. The mesh contributed no normal targets. The gate and scoring criteria were committed before either CPU phase. Reference depth entered only after numeric targets were sealed. [Protocol](../../../protocols/SMOOTHCYLINDER_NORMAL_CONSENSUS_V1.md) · [Raw prior result](../smoothcylinder-normal-screen-v1/RESULTS.md)

Errors are medians across receiving views of per-view signed-angle quantiles. Raw and consensus errors in the table use exactly the same sites. Own consensus coverage counts reference-normal sites admitted by the construction, including sites where the raw prediction failed its own facing rule.

| Region | Matched sites | Consensus own coverage | Raw median / p90 / p95 | Consensus median / p90 / p95 |
|---|---:|---:|---:|---:|
| All | 298,918 | 301,264 / 317,095 (95.0%) | 5.02° / 11.46° / 12.35° | 2.32° / 4.09° / 4.62° |
| Top cap | 141,775 | 143,082 / 154,838 (92.4%) | 11.26° / 19.47° / 20.17° | 1.87° / 3.96° / 4.51° |
| Sidewall | 135,645 | 136,549 / 136,736 (99.9%) | 4.15° / 6.61° / 7.07° | 2.76° / 4.01° / 4.36° |
| Rim | 18,186 | 18,311 / 21,944 (83.4%) | 6.85° / 13.46° / 16.96° | 2.23° / 6.23° / 7.28° |

Raw cap own coverage was 152,607/154,838 (98.6%). Consensus passed the overall view-count checks with 68/74 cap and 69/70 sidewall views. The cap p90 improved by 14.91° using the median of paired per-view differences, above the frozen 5° requirement. Paired sidewall and rim p90 improved by 2.17° and 7.47°. Cap coverage was 97.3%, 90.1% and 92.9% from the center to the outer annulus, each above 70%. The example panels show that much of the spurious orientation variation disappears on matched support.

## Elevation and confidence

| Camera elevation | Passing / eligible cap views | Raw matched p90 | Consensus matched p90 |
|---|---:|---:|---:|
| Below 30° | 5 / 10 | 5.98° | 2.54° |
| 30–45° | 13 / 14 | 7.38° | 4.27° |
| 45–60° | 18 / 18 | 9.57° | 4.25° |
| 60–75° | 20 / 20 | 53.77° | 3.96° |
| 75–90° | 12 / 12 | 64.80° | 3.98° |

The below-30° bin needed seven passing views. All five failures in that bin were coverage failures. Every qualified cap site in the five views hit the proxy. Of 1,222 rejected sites, 1,071 fell below the receiver-facing threshold and 291 fell below the donor inlier fraction, with overlap. Neither the minimum inlier count nor the viewing-spread threshold accounted for a rejection there. The retained sites on those failed views still had cap p90 errors of 1.24°–3.65°. This separates accurate retained direction estimates from insufficient distributed supervision under the frozen rule.

Within cap matches, confidence .25–.50 covered 3,825 sites with pooled median/p90 4.03°/5.91°. Confidence .50–.75 covered 137,950 with 1.82°/3.89°. No matched cap sites fell in the highest bin. Most sidewall sites fell in that bin, so the all-region confidence relationship mixes different surfaces and is not monotonic. Confidence is a measure of multi-view agreement and support, with no calibrated probability interpretation.

## Research decision and verification

Do not use this target set for guided T-A. The screen shows that robust consensus can suppress the high-angle orientation artifacts that defeated the single-view prior. The frozen admission still requires spatially distributed supervision across receiving views. Lowering the facing threshold after seeing this result would change the prospectively evaluated method. Approximate proxy correspondences and selective abstention also limit the interpretation of the matched gains.

Prioritize intrinsic geometry regularization for the next cap investigation. A geometry-only surface bending or normal-variation term should be judged against the same cap placement, depth and rim/sidewall metrics. Preserving the rim matters because suppressing genuine curvature could erase it. No such experiment was implemented or run here.

The verified job used 1,622,025 receiver casts and 29,587,624 donor casts, with 305,517 admitted lattice targets before evaluation. Construction and offline scoring took 47.56 and 29.11 seconds on four CPU threads, and each target identity and the frozen decision were rechecked. Zero GPU calls, checkpoint reads, optimizer updates or new reference renderings.

[Matched normal panels](matched-normal-panels.png) · [Confidence and elevation figure](confidence-elevation.png) · [Full numeric evaluation](evaluation.json) · [Low-elevation support breakdown](low-elevation-coverage.json) · [Execution manifest](manifest.json)
