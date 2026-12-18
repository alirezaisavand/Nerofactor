# Smoothcylinder independent scene transfer

**Frozen 300k decision: promising, with persistent top-cap failure.** The frozen tensor appearance method T-A reduces typical held depth error by 32.8%, common-support normal p95 by 37.7% and increases silhouette IoU by 2.557 percentage points relative to original NeRO N-A. Sidewall and rim improvements are substantial. The top cap has a systematic convex uplift and worse axial depth errors than N-A at all three evaluated endpoints. The favorable primary screen therefore coexists with an important local failure. This is independent scene transfer at one seed and a comparison of complete recipes. [Numeric summary](summary.json) · [Frozen depth trajectory](depth-trajectory.webp)

## Verified execution and provenance

Both original 300k histories completed in T-A-first order. The original host stopped before mesh extraction at the paired context recursion error. The separate training admission and authorized completion preserve that failure. Completion source `6e3f9de0be593b522355a3af77b31ce8c0f74430`, freeze `32bce37d88e15bca52b14cff63c8822320e6e0cb29a9a1cec26db36f10f4e38a`, authorization SHA-256 `5d84f60920d5ff386177f43895781f3cc63fb239c4c60137ae90931000d37102`. N-A and T-A each passed all three fresh owned CPU checkpoint reads, model fingerprints and both mesh policies from each 512³ field. No optimizer updates occurred. Six raw fields and twelve meshes were captured. All extraction, verification and host exit codes were zero and both containers were absent after cleanup. The CPU score used exactly 139,968,000 primary candidate-ray slots. The two native extraction phases took 77.38 and 76.89 seconds, peaking at .776/.778 GiB CUDA allocated. The host lifecycle from authorization file creation to exit took 266.6 seconds. The final CPU/host interval after the last extraction was about 105.6 seconds. [Manifest](verification-manifest.json) · [Completion authorization](authorization.json) · [Original training evidence](../smoothcylinder-native-transfer-native-complete/RESULTS.md)

Original training runtime was 8.31 h for N-A and 9.16 h for T-A, with the same initial shared geometry parameters. The main ray streams match through step 202,753 and diverge afterward, while CUDA RNG fingerprints match throughout. The 50k and 150k comparisons have exactly paired main rays. The 300k comparison retains each arm's native post-shuffle samples. T-A's 10.3% greater training time and 1.06 dB higher final native validation PSNR apply to the complete realized recipes. Neither training run was reopened.

## Held geometry

All depth quantities are axial errors in the authenticated world/2 scene units. Each reported quantile is the median of the per-camera quantiles across the ten held views. Common-support values require both predicted hits and the reference hit; normal scores additionally require a qualified depth-derived reference normal and SDF-oriented normals from both arms. Silhouette IoU pools all held pixels. Official and shared policies give numerically identical scored results at every endpoint, and both were retained.

| Step | Method | Common depth median | Common depth p95 | Common normal median | Common normal p95 | Held IoU |
|---:|---|---:|---:|---:|---:|---:|
| 50k | N-A | .017398 | .057873 | 12.32° | 29.55° | 94.096% |
| 50k | T-A | .007189 | .067159 | 8.04° | 18.31° | 98.746% |
| 150k | N-A | .007455 | .046180 | 9.06° | 26.00° | 96.616% |
| 150k | T-A | .006054 | .060402 | 7.19° | 16.20° | 99.271% |
| 300k | N-A | .009098 | .045520 | 8.62° | 25.76° | 96.700% |
| 300k | T-A | .006112 | .057930 | 6.93° | 16.06° | 99.257% |

At 300k the T-A minus N-A primary depth delta is −.00298618 against the frozen improvement margin .00090978 (10% of N-A, which exceeds the .00012 reference registration floor). The IoU increases, satisfying the frozen non-harm requirement. Typical depth improves 58.7% at 50k, 18.8% at 150k and 32.8% at 300k. The common depth p95 is higher by 16.0%, 30.8% and 27.3%, respectively. Depth tail worsening is corroborating evidence and the frozen decision remains promising. [Regional trajectories](regional-geometry-trajectories.webp)

The paired depth denominators at 50k/150k/300k are 2,303,820 / 2,366,546 / 2,371,990, with respectively 2,216,852 / 2,252,199 / 2,253,663 jointly qualified normals. The full reference inventory has 2,401,912 depth pixels and 2,270,421 qualified normal pixels. At 300k, N-A has 51,170 excess and 29,783 missing pixels, versus 17,792 and 198 for T-A. T-A's missed pixels all belong to the rim band. All twelve scored meshes have one closed edge-connected component, zero nonmanifold edges, zero boundary edges and no inconsistent two-face edges. All candidate triangle orientations qualify. Topology and silhouette cannot establish cap planarity.

## Regional recovery and the residual top failure

The fixed depth-derived regions represent 1,118,575 sidewall, 1,101,544 upper-cap and 181,793 rim pixels. The bottom cap is unobserved and its errors undefined. The metrics below use each method's own valid support, with exact denominators and per-region signed biases retained in the numeric summary.

| Endpoint | Region | N-A depth median / p95 | T-A depth median / p95 | N-A normal p95 | T-A normal p95 |
|---:|---|---:|---:|---:|---:|
| 50k | Sidewall | .01158 / .03427 | .00221 / .00558 | 21.13° | 2.07° |
| 50k | Top cap | .02720 / .06344 | .04086 / .08088 | 29.01° | 18.76° |
| 50k | Rim | .02523 / .07254 | .00220 / .00890 | 77.15° | 33.13° |
| 150k | Sidewall | .00359 / .01092 | .00090 / .00376 | 13.13° | 1.85° |
| 150k | Top cap | .02037 / .05349 | .03750 / .07267 | 25.30° | 16.77° |
| 150k | Rim | .02020 / .05204 | .00291 / .00830 | 82.59° | 30.15° |
| 300k | Sidewall | .00453 / .01545 | .00140 / .00351 | 21.60° | 1.71° |
| 300k | Top cap | .02070 / .05200 | .03595 / .06962 | 24.91° | 16.53° |
| 300k | Rim | .02211 / .05606 | .00275 / .00758 | 78.69° | 24.55° |

At 300k T-A reduces sidewall depth median by 69.1%, depth p95 by 77.3%, and normal p95 by 92.1%. Rim depth median falls 87.6%, with the normal tail 68.8% lower. On the cap, depth median is 73.7% higher and p95 33.9% higher, despite 33.6% lower normal p95. N-A's cap hit coverage is 1,088,545 of 1,101,544, and T-A covers every cap reference pixel. The better support increases exposure to difficult rays, so own-support depth ratios alone cannot isolate the cap's shape difference. The independent mesh sections below establish the actual spatial deformation. On the near-top camera 50 both arms cover all 195,862 cap reference pixels. N-A's median signed axial error is −.00377 while T-A's is −.02511. The discrepancy therefore persists even where support matches exactly.

### Mesh-only cap examination

All 1,101,544 held reference cap pixels backproject to z=.300 with signed height offset median +.00000034 and p05/p95 −.0000452/+ .0000449. This authenticates a planar visible cap within the quantized depth model. The originally unavailable Blender geometry and the bottom face remain unverified.

The following post-hoc diagnostic uses wholly interior upper-half triangles (radius <.283, z>0), weighted by their projected XY area. Height is the actual triangle-centroid z minus the reference z=.300. The sections intersect the saved mesh triangles with x=0 and y=0. No extra primary rays, model queries or extraction were performed. These are mesh-topography diagnostics, with projected triangle-area fractions rather than first-hit pixel fractions.

| Endpoint | N-A median height offset | T-A median height offset | T-A central r<.1 median | T-A projected fraction >.01 above cap |
|---:|---:|---:|---:|---:|
| 50k | +.00477 | +.02826 | +.05367 | 89.37% |
| 150k | +.00677 | +.02586 | +.04852 | 88.64% |
| 300k | +.00367 | +.02476 | +.04659 | 87.18% |

N-A exhibits asymmetric rising and falling lobes, including depressions near the outer cap. T-A gives a more symmetric convex dome peaking near the center. Its median interior uplift falls by about 12.4% from 50k to 300k, leaving a sizeable residual. At 300k the central median height error is .04659 (about 7.8% of the .600 reference object height), and the projected-area-weighted interior height p95 is +.04751. 87.18% of the selected projected triangle area sits over .01 above the true plane. The total projected area of selected T-A triangles is ~98.7% of the nominal disk area; this counts projection area, not visibility or exact unique coverage. N-A's top-plane height errors remain mixed, with interior p05/p95 −.03301/+ .03409. The deformation is not attributable to a uniform world scale or a gross silhouette mismatch. [Plan view height maps](top-cap-height-maps.webp) · [Orthogonal mesh sections](top-cap-sections.webp)

## Scientific conclusion and next experiment

Smoothcylinder supplies independent scene evidence that the selected tensor appearance recipe improves substantial observed geometry, consistent with the promising Sphere outcome. It also exposes a distinct failure mode: reproduction of the circular highlight structure remains compatible with an incorrectly curved cap even when sidewalls, rim and silhouette are recovered accurately. Orientation, axial displacement and photometry differ in their sensitivity to the deformation. The measured uplift does not establish whether the responsible factor is anisotropic illumination/appearance ambiguity, the frozen moment approximation, other native appearance limitations, or their interaction with optimization and geometry priors. The historical Blender material graph is unavailable. The Stage-I tensor field is latent and was not extracted or physically calibrated in this experiment. The evaluation is restricted to ten upper-hemisphere views, one seed and an RGB-only complete-recipe comparison, with native data order divergence late in training. These results support useful geometry transfer with regional qualification.

Retain the existing V2 method and the planned Sphere Stage-II material recovery comparison as the next priority. Keep Smoothcylinder's cap deformation as explicit negative regional evidence in the paper. Future mechanism work should target planar-cap surface placement and material-light ambiguity under controlled reference lighting and geometry, with no additional broad scalar ablation by default. Independent-seed confirmation and external comparisons remain open.
