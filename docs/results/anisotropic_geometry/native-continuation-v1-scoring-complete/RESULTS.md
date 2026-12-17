# Sphere V2 at 300k

**Frozen 300k geometry decision: promising.** T-A reduced normalized symmetric surface error by **59.6%** against I-A and **74.6%** against original NeRO on the same anisotropic observations. The advantage was strongest at 300k. T-A had **29.4% higher** symmetric distance than I-A at 150k even as its held normal and depth tails improved. The original 50k promising result and the historical inconclusive global screen retain their original decisions. This continuation is single-seed developmental evidence. [Numerical summary](summary.json) · [Geometry trajectories](geometry-error-trajectory.svg)

## Geometry trajectories

“N-A” here means original scalar NeRO on anisotropic observations. Its authenticated archive label is **N-I** because the historical run labels were reversed. The actual archive N-A used isotropic observations and is retained as context in the numerical summary. Metrics below use shared-policy meshes, normalized symmetric distance from seed 6033, and the median of ten held-camera own-support p95 values for normals and axial depth. The historical normal column uses the archived global-flip diagnostic for consistently inward-wound meshes. The I-A/T-A normal scores use SDF-qualified outward orientation.

| Updates | Method | Symmetric distance | Fitting-visible distance | Held normal p95 | Held depth p95 | Held IoU |
|---:|---|---:|---:|---:|---:|---:|
| 50k | N-A | .001444 | .001444 | 6.67° | .01188 | 98.929% |
| 50k | I-A | .001183 | .001193 | 6.61° | .01090 | 98.887% |
| 50k | T-A | .000937 | .000854 | 2.96° | .00617 | 99.396% |
| 150k | N-A | .001748 | .001696 | 4.26° | .01110 | 98.920% |
| 150k | I-A | .000720 | .000718 | 3.65° | .00619 | 99.273% |
| 150k | T-A | .000931 | .000877 | 2.30° | .00513 | 99.345% |
| 300k | N-A | .000471 | .000463 | 3.47° | .00304 | 99.751% |
| 300k | I-A | .000297 | .000292 | 2.63° | .00279 | 99.653% |
| 300k | T-A | .000120 | .000117 | 1.92° | .00104 | 99.906% |

At 300k T-A improved fitting-visible distance by 59.8% over I-A and by 74.6% over N-A. On 3,388,751 held pixels common to both V2 arms with qualified normals, T-A reduced normal p95 by 27.0% and depth p95 by 62.7%. The contextual own-support comparisons with N-A give 44.8% lower p95 using the historical global-flip angle diagnostic and 65.8% lower depth p95. T-A gained .253 percentage points IoU over I-A and .155 over N-A. T-A produced 1,417 excess and 1,772 missing held hits, versus 8,523 and 3,278 for I-A. All three shared-policy endpoints at 300k were single closed components without nonmanifold edges.

The 300k T-A minus I-A distance delta was −.000177153. The frozen practical margin was .000029706, including a two-seed numerical repeat allowance of .000000578 and a fixed distance floor term. No frozen non-harm clause triggered. At 150k, the distance delta of +.000211694 crossed the .000071958 margin, with 22,134 missing held hits for T-A versus 10,850 for I-A. The fixed 300k decision does not erase this intermediate trade-off. [Held camera 10 at 150k](camera-10-150000-comparison.webp) · [Held camera 60 at 300k](camera-60-300000-comparison.webp)

## Localized inward deformation

The historical N-A lower-hemisphere defect appeared at 150k with 3,177 of 262,144 area samples at least .01 scene units inside the reference median radius. At 300k 3,274 samples crossed that threshold, all below the equator and mapped to fitting-visible reference triangles. Affected 300k samples were 1.249% of reconstructed area, with inward depth p95 of .03010. At the same endpoints neither I-A nor T-A had a sampled threshold crossing. The historical defect did not recur in T-A on this acquisition. Its absence in I-A leaves the role of the anisotropic tensor in preventing the dent unresolved. The visibility labels describe nearest reference triangles. [Longitude–latitude distributions](inward-deformation.svg)

## Latent widths and spatial associations

Principal widths are the square roots of the saved bandwidth eigenvalues. Effective roughness here is the scalar actually sent to the native roughness-dependent appearance path, √det(Q), equal to the product of those widths. All quantiles in the table weight mesh vertices equally.

| Arm and step | Median minor width | Median major width | Median width ratio | Ratio p95 | Effective roughness median [p05, p95] |
|---|---:|---:|---:|---:|---:|
| I-A 150k | .351 | .351 | 1.00 | 1.00 | .123 [.071, .276] |
| T-A 150k | .092 | .924 | 10.07 | 12.02 | .082 [.054, .088] |
| I-A 300k | .352 | .352 | 1.00 | 1.00 | .124 [.068, .268] |
| T-A 300k | .082 | .904 | 11.08 | 13.26 | .072 [.042, .078] |

I-A maintained nearly the same median effective roughness across endpoints. T-A's effective roughness was spatially narrower in range but its median fell by about 11% while anisotropy contrast increased. RMS width gives a different ordering: .642 for T-A versus .352 for I-A at 300k. Any consistency claim therefore depends on the scalar roughness definition. T-A had eligible principal axes at all 223,774 and 225,309 shared-mesh vertices. Their world directions are sign-ambiguous. These large width ratios, under a fitted appearance and learned illumination objective, do not establish physical roughness or recovered BRDF anisotropy.

I associated interpolated tensor ratios with the already measured surface errors by reconstructing the original area-sample indices and barycentric weights, verifying exact equality to the saved sampled radii. There were no new distance or ray queries. In the fitting-visible set the descriptive Spearman correlation of T-A ratio with unsigned distance changed from +.331 at 150k to −.206 at 300k while its correlation with signed inward deviation remained positive (+.329 and +.317). The much smaller less-observed subsets differed, so these associations cannot establish a monotonic geometry mechanism. The archived camera-5 full-raster display RGB RMSE was .03256 versus .03152 for I-A/T-A at 150k and .03599 versus .03803 at 300k. Pixelwise associations between tensor ratio, residual RGB, and axial depth remain uncomputed.

## Execution and next direction

The independent successor checks reproduced each arm's first resumed update. Ray batches were identical through absolute update 202,753. They differed on all 97,247 later batches after the native reshuffle. CUDA RNG fingerprints remained equal, whereas the CPU RNG streams differed. The 150k comparison has exact main-ray pairing, and the 300k result compares the realized complete histories with arm-specific post-shuffle sampling. Restoration reproducibility does not establish equivalence to uninterrupted histories or isolate architecture from later data ordering.

The scorer completed and saved all frozen primary geometry metrics in 140.0 s, with 1,049,760,000 primary rays, 8,912,896 closest-point queries and 29,605,216 numeric triangle tests. The subsequent reporting helper stopped with `KeyError: 'cameras'` because it read the trimmed 50k metrics instead of the archived full verification. The recovery launcher exited 1. This report uses the already written geometry verification and its checked artifact manifest, the full archived pilot, the historical winding audit and captured tensor/RGB arrays. The failed helper was neither restarted nor replaced with a new raycast. [Scoring artifact manifest](artifact-manifest.json) · [Preserved error](recovery-console.txt)

Use N-A and T-A only for Smoothcylinder, with existing RGB for fitting and authenticated depth for evaluation. Reserve another scalar arm for a specific mechanism question. Prioritize Stage-II material recovery as the test of practical inverse rendering, with quantitative diffuse–specular disentanglement, effective roughness consistency and material–illumination ambiguity evaluated alongside relighting.
