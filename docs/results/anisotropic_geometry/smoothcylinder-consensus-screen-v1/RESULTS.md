# Smoothcylinder sparse consensus CPU screen

All predeclared sparse-supervision gates passed. Prepare one exploratory 50k guided T-A history against original T-A. The original consensus dense-prior admission failure and the negative intrinsic-normal V2 result remain unchanged. [Original consensus](../smoothcylinder-normal-consensus-v1/RESULTS.md) · [Intrinsic V2](../smoothcylinder-intrinsic-screen-v2/RESULTS.md)

## Coverage and accuracy

The archived valid leave-one-view-out normals and confidence were expanded within complete, coherent lattice cells. Pixels outside those cells or with a facing dot at or below .20 abstained. Fitting reference files were opened only after the world-normal and weight array was written and hashed.

The seal contains 18,099,136 targets across 103,809,600 full-raster sites (17.43%). The mean weight over all raster sites is .1187. Under uniform sampling this is about 89 target-bearing rays per 512-ray batch before the renderer's mass and coherence checks. All 89 fitting cameras cover at least 40% of their valid reference-normal sites. Overall reference-normal coverage is 88.69%.

| Region | Target-bearing reference sites | Coverage | Matched sites | Raw → target matched p90 | Median paired p90 gain |
|---|---:|---:|---:|---:|---:|
| All | 17,996,102 / 20,291,029 | 88.69% | 17,891,015 | 11.53° → 4.02° | 6.42° |
| Cap | 8,746,491 / 9,912,234 | 88.24% | 8,676,160 | 19.48° → 3.98° | 15.39° |
| Sidewall | 8,534,117 / 8,750,374 | 97.53% | 8,501,149 | 6.58° → 3.95° | 2.18° |
| Rim | 514,774 / 1,400,777 | 36.75% | 513,085 | 12.52° → 5.00° | 6.92° |

Angle columns are medians across cameras. The paired gain is computed within each camera first. Cap annulus coverage was 94.64%, 86.72% and 87.79%. Cap coverage across the five elevation bins was 71.86%, 85.71%, 86.47%, 89.59% and 92.22%. The lowest bin still abstains more often. Rim targets are accurate on the retained sites and relatively sparse, which makes independent rim non-harm testing important.

Confidence weights are support/agreement scores adjusted for facing angle. Their association with angular accuracy is nonmonotonic. For example, cap p90 errors across the effective weight bins up to .75 are 2.81°, 4.89° and 3.84°, over 119,479, 485,657 and 8,141,355 sites respectively. The highest bin is empty on the cap. Both view geometry and region mix affect these summaries. Interpolated pixels also share donor evidence, so the pixel totals measure training coverage and do not represent independent observations.

## Cost and interpretation

Construction and scoring took 8.39 s and 59.24 s on four CPU threads. The 1,660,953,728-byte target array is external to Git. There were zero new inference calls, ray casts, optimizer updates, checkpoint reads or reference renderings. Reuse depends on the original T-A shared-policy 50k proxy, the 89 StableNormal predictions and the archived CPU fusion (47.56 s and about 31.2M casts). A deployment without that evidence would pay for the initial reconstruction, extraction, predictions and fusion before the new guided run. The matched 50k comparison controls the guided history's update budget. It does not match that end-to-end preprocessing cost.

The original high-coverage consensus test failed on low-elevation coverage. This pass answers a different, prespecified sparse-supervision question and keeps the same grazing cutoff. The accuracy gain is evidence for a useful orientation signal, with approximate correspondence and unknown transfer to early geometry. It gives no direct constraint on absolute surface depth. Compare cap height and planarity as well as held depth and normal errors before and after the loss ends at 20k. Preserve sidewall, rim, silhouette and RGB guardrails. The historical control has only a 50k extracted mesh in the screening window, so earlier mesh evolution is descriptive within the guided arm.

## Preparation checks

Nine focused host CPU tests passed. They cover the actual generated dispatcher and installer, row-major lookup, abstention at holes, edges and grazing angles, angular gradient scaling, runtime schedule, output handling and launcher isolation. A device-disabled container check in the pinned Python 3.8.10 and PyTorch 1.8.1+cu111 runtime passed native dispatcher construction, zero-confidence handling, detached weights and finite second-order orientation derivatives. No production model or optimizer was constructed in the check. Host preflight authenticated the original T-A control and the actual staging path produced the exact worker and target file inventories in a temporary directory.

[Representative target, weight and error panels](targets.png) · [Per-camera evaluation](evaluation.json) · [Target seal](targets.json) · [Execution protocol](../../../protocols/SMOOTHCYLINDER_CONSENSUS_SCREEN_V1.md)
