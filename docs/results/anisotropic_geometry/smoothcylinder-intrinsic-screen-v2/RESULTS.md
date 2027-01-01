# Smoothcylinder intrinsic-normal V2 results

**Frozen 50k decision: harmful.** The temporary intrinsic normal term improved sidewall depth and camera-5 RGB PSNR, while worsening cap placement and rim depth. Retain original T-A. The complete V2 run passed its execution and scientific verification checks. [Frozen V2 protocol](../../../protocols/SMOOTHCYLINDER_INTRINSIC_SCREEN_V2.md) · [Preserved V1 failure](../smoothcylinder-intrinsic-screen-v1/RESULTS.md)

## Matched 50k comparison

Depth is in authenticated scene units. Regional depth and signed-normal values are medians of the per-view quantiles on paired support. Silhouette IoU uses each mesh's full held raster. Positive cap elevation is above the reference plane at z=.300.

| Held metric | Archived T-A | Intrinsic T-A |
|---|---:|---:|
| Median cap elevation | +.02826 | +.03186 |
| Central cap median elevation, r < .10 | +.05367 | +.05874 |
| Cap vertical p95–p05 spread | .04784 | .05017 |
| Cap axial depth median / p95 | .04086 / .08088 | .04628 / .08849 |
| Cap signed-normal p95 | 18.76° | 20.83° |
| Sidewall axial depth median / p95 | .00221 / .00558 | .00134 / .00412 |
| Sidewall signed-normal p95 | 2.07° | 2.13° |
| Rim axial depth median / p95 | .00219 / .00890 | .00424 / .01432 |
| Rim signed-normal p95 | 33.13° | 34.53° |
| Overall axial depth median / p95 | .00712 / .06695 | .00817 / .07332 |
| Overall signed-normal p95 | 19.25° | 21.40° |
| Full-raster silhouette IoU | 98.746% | 98.604% |
| Camera-5 validation PSNR | 21.575 dB | 22.633 dB |

Common cap depth worsened by .00542 scene units, exceeding its frozen .00409 harm margin. Rim depth worsened by .00205 against a .000219 margin. Rim recall improved by 2.34 percentage points, and its normal p95 increase stayed below 3°. The silhouette loss of .142 percentage points met its .50-point non-harm limit. The sidewall passed its non-harm criteria. Cap elevation and spread both worsened, within their individual .005 harm margins.

The 50k comparison uses 2,388,729 common depth pixels and 2,270,207 common qualified normals across ten held cameras. Both meshes hit all 1,101,544 reference cap pixels, with 1,088,680 qualified paired cap normals. Projected interior cap areas were approximately 98.8% of nominal for both. Intrinsic T-A decreased total missed pixels from 11,731 to 6,089 and increased excess hits from 18,623 to 27,820. All scored meshes had one closed connected component with no nonmanifold or open boundary edges.

## Geometry evolution and activity

Early mesh rows describe the treated history on own support. The archived 50k mesh is the sole matched geometry endpoint. The normal term was active from 1k to 20k.

| Intrinsic T-A snapshot | Cap median elevation | Cap spread | Cap depth median | Sidewall depth median | Rim depth median | IoU |
|---|---:|---:|---:|---:|---:|---:|
| 5k | −.00290 | .30107 | .03675 | .08118 | .05540 | 78.73% |
| 15k | +.04064 | .26209 | .06766 | .05519 | .01182 | 87.98% |
| 30k | +.03567 | .05501 | .05192 | .00595 | .00633 | 97.79% |
| 50k | +.03186 | .05017 | .04628 | .00134 | .00416 | 98.60% |

The large early vertical spreads and incomplete cap support qualify the near-zero 5k median. Cap elevation, spread and depth improved from 15k to 30k and again from 30k to 50k. These within-history changes after switch-off did not produce a cap or rim improvement over T-A at the matched 50k endpoint. The screen does not establish a lasting geometry benefit. RGB PSNR improved alongside worse cap and rim geometry, illustrating why native image reconstruction cannot substitute for geometry evaluation.

The active window covered 19,000 updates and scheduled 1,216,000 ray slots. It used 252,880 extra SDF and gradient points, equivalent to 63,220 anchors with four queries each. Of the active updates, 18,184 performed extra queries and 816 returned without them. The 77 probes recorded 562 qualified pairs, including 48 above the .10 chord scale. The unweighted first and last probe losses were .31963 and .02815 on their respective sampled pairs. The counts and sampled losses establish that the term ran, while changes in sampled sites limit trajectory interpretation.

## Execution and interpretation

The full initializer and 1k network fingerprint matched T-A. Main rays and CUDA RNG matched through all 50k updates. CPU RNG first differed on update 20,002 and differed for the remaining 29,999 updates. The cause of that divergence was not isolated. Interpret the comparison as one realized matched initialization and main-sampling experiment at a single seed.

Training completed 25.6 million main rays and 4.096 billion main sample slots in 5,502.90 seconds, peaking at 7.84 GiB CUDA allocation. Ten RGB validations completed. Extraction took 99.21 seconds for four 512³ grids with both mesh policies. The native phases used one fresh owned 1k checkpoint read and four extraction reads. CPU scoring used 58,320,000 candidate-ray slots, and the host verified cleanup of both containers. No historical checkpoints were loaded and no execution exceeded 50k.

The local tangent-normal penalty measures angular variation but provides no independent cap-height anchor. This result does not support adopting or extending the frozen treatment. Preserve the sidewall benefit, the cap and rim harm, and the prior normal-screen evidence when considering a mechanism that can constrain surface placement.

[Cap maps](cap-screen.png) · [Geometry and activity trajectories](cap-trajectory-and-activity.png) · [Matched validation previews](validation-previews.webp) · [Numeric summary](geometry-summary.json) · [Verification](verification.json) · [Execution manifest](execution-manifest.json)
