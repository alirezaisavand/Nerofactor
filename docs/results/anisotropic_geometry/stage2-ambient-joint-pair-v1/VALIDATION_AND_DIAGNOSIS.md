# Completed Sphere Stage-II histories and held-integration diagnosis

**Decision: BLOCKED at independent held numerical admission.** Both frozen 10k histories are complete and independently verified. Preserve their numeric endpoints and all previous evidence. The original held execution stopped before either recovered field was independently rendered. No retry, additional scientific render, primary-ray query or checkpoint load was performed during this diagnosis.

## Execution and matched initialization

Both isolated compatibility measurements passed, with pooled relative L2 .003348 for N-A and .004399 for T-A, zero failing channels, and adequate precision. Each arm completed exactly 10,000 optimizer updates and five fresh owned checkpoint roundtrips, with 5,120,000 fitting exposures. The initial state SHA-256 is identical. The complete 10,000-row uniform sampling and Gaussian ledgers agree byte-for-byte. The photometric index streams follow the different receiving inventories, as frozen.

| Quantity | N-A | T-A |
|---|---:|---:|
| Fitting observations | 1,885,970 | 1,887,694 |
| Native shader calls | 12,018 | 12,018 |
| Native shadow slots | 9,426,763,776 | 9,427,353,600 |
| Native training seconds | 966.22 | 975.00 |
| Peak CUDA allocated (GiB) | 6.416 | 6.422 |
| Final own-support native validation RGB RMSE | .05993 | .05337 |

The held worker authenticated and reloaded N-A's learned illumination numerical state with exactly zero map discrepancy. It saved 10,240 Oracle primary-ray slots, 96,993,280 independent visibility-direction slots and 193,986,560 BRDF point-directions. Receiving-material predictor queries and receiving-field shadow work remained zero. The native held exit code was 1 and the host wrapper recorded 125. The held receipt retains `cleanup_verified=false` after the scientific failure. The host container-absence record is present, and a subsequent process check confirmed that no owned containers or tmux launchers remained and GPU 0 had returned to 1 MiB usage.

## Held integration failure

The first fixed-material Oracle camera (10), with no learned material or light involved, failed the existing absolute and pooled relative convergence requirements (.003 and .002). Among its 280 baseline 256²/512² panel pixels, 90 have a component/channel discrepancy above .003. The frozen maximum per-view refinement count is 32. The first selected pixel, ID 28218, also fails the 1024²/2048² refinement pair, specifically under original HDR illumination.

| Camera 10 component | Base maximum absolute | Base relative L2 |
|---|---:|---:|
| Original diffuse | .003356 | .022923 |
| Original specular | .077499 | .056674 |
| Original RGB | .079535 | .051688 |
| Rotated diffuse | .004886 | .027637 |
| Rotated specular | .029125 | .024903 |
| Rotated RGB | .030173 | .023359 |

| Refined pixel 28218 | RGB red at 1024² | RGB red at 2048² | Absolute change |
|---|---:|---:|---:|
| Original diffuse | .033068 | .033226 | .000158 |
| Original specular | .615199 | .620612 | .005412 |
| Original RGB | .648268 | .653838 | .005570 |
| Rotated RGB | .174531 | .174629 | .000098 |

The original red specular difference drives the mandatory stop. The visibility fractions at the refined grids are .988509 and .988569. The captured values establish a numerical convergence failure, rather than evidence about either reconstructed material field. The independent first-order quadrature controls and both native compatibility panels had passed. Pixel-level values and all component/channel differences are retained in [offline-diagnosis.json](offline-diagnosis.json). The [failure map](oracle-quadrature-failure.png) shows that the base-grid discrepancy extends well beyond the selected pixel.

The frozen HDR is a 4096×2048 raster. After applying the original strength, its luminance has median .13155 and maximum 119.63. Ranking texels by luminance multiplied by center-row sine weight, the brightest 0.1% account for 29.64% of sampled spherical luminous mass. The strong concentration and the original-versus-rotated difference support insufficient angular resolution of the nonuniform illumination as an important numerical mechanism. The captured visibility counts do not resolve spatial visibility differences, and the arrays do not establish a unique cause of the quadrature error. The existing 32-pixel refinement allowance cannot resolve 90 baseline absolute failures merely by adding one higher grid for the selected pixel.

## Exploratory validation-view material comparison

The held physical endpoint comparison is incomplete. To extract useful evidence from the completed histories without further model calls, compare their saved validation camera 5 numeric maps. The accepted Cycles depth and named world-normal channels supply isolated evaluation-only surface labels. Use the original axial-depth scale, exact `4j+1` raster sampling, positive facing, unit-normal qualification, .02 scene-unit correspondence threshold and the existing authored azimuthal tangent convention. This yields 20,948 common qualified observations of 21,031 valid reference observations. The validation support is distinct from the frozen independent ten-camera held panel.

| Common validation quantity | N-A | T-A |
|---|---:|---:|
| Source-transported Q median | .600034 | .600028 |
| Source-transported Q p95 | .601818 | .600394 |
| Source-transported Q p99 | .611674 | .601565 |
| Receiving-plane Q median | .600033 | .600028 |
| Major width median | 1.0000 | 1.0000 |
| Minor width median | .04108 | .04030 |
| Major signed bias mean | +.20943 | +.20943 |
| Minor signed bias mean | -.02725 | -.03242 |
| Width ratio median | 24.343 | 24.813 |
| Normalized anisotropy gap median | .99663 | .99676 |
| Geometric mean width median | .20268 | .20075 |
| Common eligible orientation median (degrees) | .1532 | .1294 |
| Common eligible orientation p95 (degrees) | 1.1946 | .5944 |
| Common eligible orientation p99 (degrees) | 3.1405 | 1.2456 |
| Base-color MAE mean | .07693 | .07693 |
| Metallicity mean | .77894 | .75149 |
| Signed metallicity bias mean | -.12106 | -.14851 |
| Normal error p95 (degrees) | 2.7262 | 1.0303 |
| Position error p95 (scene units) | .002148 | .001062 |

All 20,948 qualified observations are orientation eligible in both fields. T-A reduces normal-error p95 by 62.2%, position-error p95 by 50.5% and common-eligible director-error p95 by 50.2%. This is consistent with improved transfer of the authored orientation field on the more accurate receiving geometry. Median transported tensor error is essentially identical. Both fitted major widths saturate at their upper bound and minor widths concentrate near their lower bound. The authored MULTI_GGX parameters are .79057/.07906 (ratio 10). The estimated Beckmann widths must be interpreted as parameter-equivalent diagnostics because the two distributions and multiple-scattering behavior differ. Even under that qualified interpretation, the width bounds, ratios and scalar parameters show substantial ambiguity. Mean base colors are approximately (1, 0, .0000054) and (1, 0, .0000056), versus authored (.80007, 0, .03088). Both metallicity estimates are biased downward, with the larger bias for T-A.

The [material distributions](validation-material-distributions.png) show the severe shared width saturation and narrower T-A geometry/orientation error distributions. No orientation or roughness conclusion is extrapolated from this validation camera to unseen views.

## Native reconstruction, components and illumination

| Common validation RGB component | N-A RMSE | T-A RMSE | N-A relative L2 | T-A relative L2 |
|---|---:|---:|---:|---:|
| Total | .05893 | .05301 | .23158 | .20833 |
| Diffuse | .02201 | .02517 | 1.13702 | 1.29997 |
| Specular | .06294 | .06010 | .25835 | .24670 |

The more accurate T-A geometry gives 10.0% lower native RGB RMSE and 4.5% lower specular RMSE on the common validation support. Diffuse RMSE increases by 14.3%. The twice inner product of the diffuse and specular residuals is -55.17 for N-A and -83.77 for T-A, demonstrating stronger negative residual coupling in this comparison. The full Cycles combined raster also includes the environment pass and residual component closure, so these two residuals are not an exact decomposition of every combined RGB discrepancy. The admitted component repeat uncertainty is retained, particularly the approximately 7–10% relative diffuse repeat uncertainty.

| Learned-light comparison to original HDR component | N-A | T-A |
|---|---:|---:|
| Raw spherical relative L2 | 1.15501 | 1.15389 |
| Gain-aligned spherical relative L2 | .98712 | .98646 |
| Evaluation-only global gain | .21056 | .21507 |

The learned light recovers very little of the sharp HDR directional structure under this measure. Its spherical mean RGB is (.34536, .34302, .34370) for N-A and (.33467, .33552, .33676) for T-A. The original scene contains a finite-radius point source, and the native zero-indirect directional model cannot reproduce its spatial dependence or Cycles full-scene transport. Parameter saturation, near-achromatic light, chromatic bias and opposing component residuals provide evidence of material–illumination compensation. They do not establish which regularizer or model discrepancy causes the compensation. Native validation accuracy alone gives no established evidence of novel-light generalization.

The [component reconstruction](validation-rgb-components.png), [illumination maps](validation-illumination.png) and [trajectories](validation-trajectories.png) show the available numerical and visual evidence. T-A's improved geometric accuracy and specular appearance on camera 5 coexist with considerable width and material/light ambiguity. The conclusion is mixed even before independent relighting is evaluated.

## Remaining work

Reuse the two verified numeric material/light endpoint exports and the original admitted compatibility receipts. No material retraining or historical checkpoint deserialization is needed. The next required experiment is a single evaluation-only continuation under a separately reviewed exact freeze. Preserve the ten held cameras, 32×32 panel, common physical support definition, both HDR orientations, five receiving-field routes, fixed-material Oracle control, Cycles references and the .003/.002 convergence criteria. Preserve all failed base and refined arrays. The native material objective and recovered tensors remain fixed.

A simple increase of the one refined pixel's grid is insufficient for the measured baseline coverage. Prepare environment-aligned, adaptive deterministic angular integration of the same bilinear HDR, with accurate cell solid angles and refinement distributed over the high-radiance regions. Reuse the existing independent Beckmann kernel, shared visibility backend and exact component reduction. The established slope-space integration offers an additional numerical control for narrow Beckmann lobes. Require agreement with independently refined angular quadrature on the saved problematic camera/pixel and a fixed geometry-defined panel before conditional completion of the original held routes. Count the actual dispatch and freeze a new bounded work envelope in advance. This is a numerical evaluation repair. It requires no changes to the fitted material or light definitions, no relaxation of convergence criteria and no additional geometry or material optimizer updates.

The original execution's authorization is consumed. No additional GPU experiment has been launched. Keep the successful V2 geometry representation and both Stage-II histories immutable. The paper's downstream material and unseen-light conclusions remain pending independent evaluation.
