# Sphere V2 · verified CPU scoring recovery

**The recovery completed. The frozen global anisotropy screen was inconclusive.** The scorer used actual isotropic data from archived N-A and actual anisotropic data from archived N-I. All 12 saved meshes were verified and scored. Both exit codes were 0. The continuation used 1,516,320,000 primary-ray slots and 13,107,200 nearest-surface queries. It took 3 min 55.45 s including verification, with 188.24 s in the geometry stage and a process peak RSS of 3.15 GiB. Both native histories, original label records and the earlier verifier failure remain archived. [Resource receipt](resources.txt) · [Authorization](authorization.json) · [Verified output manifest](artifact-manifest.json)

## Primary comparison

At 300k the shared-policy whole-surface symmetric distance was **0.00029309** for isotropic and **0.00047139** for anisotropic, normalized by the reference diagonal. The anisotropic error was **60.8% higher**. The absolute gap of **0.00017830** exceeds the 20% relative margin of 0.00005862 and falls below the frozen combined threshold of **0.00143135**. The aggregate uncertainty was **0.00047712**, formed from the reference faceting term 0.00018762 plus the larger of the empirical sampling bound 0.00028950 and observed repeat spread 0.00000261. The frozen decision uses three times that uncertainty when it dominates the relative margin. All three corroborating comparisons were adverse for anisotropic. [Primary receipt and endpoint values](summary.json)

| 300k shared-policy metric | Isotropic | Anisotropic |
|---|---:|---:|
| Predicted → reference mean distance, scene units | .0004341 | .0007280 |
| Reference → predicted mean distance, scene units | .0004352 | .0006702 |
| Whole-surface F at .005 / .01 / .02 of reference diagonal | 1 / 1 / 1 | .98610 / .99302 / .99953 |
| Fitting-visible symmetric error, normalized | .00029070 | .00046344 |
| Held silhouette IoU | 99.8065% | 99.7513% |
| Held silhouette precision | 99.8228% | 99.9269% |
| Held silhouette recall | 99.9836% | 99.8242% |
| Held false positives / false negatives | 6,022 / 555 | 2,477 / 5,966 |
| Held axial absolute depth p95, median across cameras | .002320 | .003037 |
| Held signed normal p95, median across cameras | 179.671° | 179.621° |

The fitting-visible restriction used 12,122 of 12,288 reference triangles and 257,709 of 262,144 reference samples in the primary draw. The anisotropic error remained higher on that subset. The signed normal scores reflect a winding reversal. The nondegenerate faces in all 12 exported meshes wind inward and the reference winds outward. Keeping the frozen values intact, an audit calculated the diagnostic global-flip angle from the saved quantiles. The 300k held median-camera p95 would be 2.168° for isotropic and 3.474° for anisotropic. No faces or frozen scores were changed. [Winding and normal audit](normal-winding-audit.json)

![Surface error, held silhouettes and held depth tails across all three endpoints](geometry-trajectories.png)

## Refinement and localized failure

| Shared-policy endpoint | Isotropic whole-surface error | Anisotropic whole-surface error | Anisotropic samples at least .01 inward | Estimated anisotropic affected area |
|---:|---:|---:|---:|---:|
| 50k | .00087982 | .00144355 | 0 / 262,144 | 0 |
| 150k | .00106689 | .00174763 | 3,177 / 262,144 | .02765 scene units² |
| 300k | .00029309 | .00047139 | 3,274 / 262,144 | .02879 scene units² |

Both conditions deteriorated in whole-surface distance from 50k to 150k and improved by 300k. The anisotropic arm had higher global error at the first observed endpoint. Its inward deformation crossed the .01 reporting threshold between 50k and 150k and deepened during later refinement even as its global error fell. No isotropic sample crossed that threshold at any observed endpoint. The two policies yielded essentially identical geometry metrics. The six shared-policy meshes each had one component, with no open boundaries or nonmanifold edges. The saved official triangulations retained the reported exact degenerate faces. [Both policies and all endpoints](summary.json)

At 300k the anisotropic defect covered an estimated **1.249%** of the reconstructed surface. The affected samples had median, p95 and maximum inward radial deviation of **.01803, .03010 and .03250** scene units. The footprint was entirely below the equator, within sampled bounds of x [−.263, −.080], y [−.152, .301] and z [−.370, −.278]. The densest 10° bin was longitude 150–160° and latitude −60 to −50°. All 3,274 affected samples mapped to fitting-visible reference triangles at 300k. At 150k, 375 of 3,177 affected samples mapped to less-observed triangles. The visibility definition follows nearest reference triangles in the fitting rasters and does not establish whether the reconstructed dent itself was visible in every fitting view. [Spatial metrics](summary.json) · [Center sections](../baseline-v2-native-complete/mesh-sections.png) · [Camera 5 RGB and native normals](../baseline-v2-native-complete/camera-5-endpoints.jpg)

![Inward deformation over longitude and latitude for the shared-policy meshes](inward-deformation.png)

## Research decision

**Defer fitting the proposed 144-feature physical harmonic-moment approximation.** This one matched pair measures a localized defect associated with the anisotropic observations and a global error gap that fails the predeclared numerical margin. The scores cannot isolate appearance mismatch from the effects of later ray-order divergence. If the local failure is the next scientific priority, use a prospectively defined spatial endpoint and an independent matched replication under a tighter reference uncertainty budget. Preserve the current global criterion and fixed 300k result for this acquisition. [Original paired training evidence](../baseline-v2-native-complete/RESULTS.md)
