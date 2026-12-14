# Gate 37 V4 · Temporary normal guidance on Bear at 50k

**Both arms completed and passed verification. Keep G0 as the control.** Temporary normal guidance reduced several large depth and surface-distance errors. It lowered held silhouette IoU in all ten cameras, barely moved the inner-wall normal median, and left the tray filled. The matched result does not support adopting this loss for tray reconstruction. [Frozen protocol](../../../protocols/BEAR_NORMAL_GUIDANCE_GATE37_V1.md) · [Full numerical results](analysis.json.gz) · [Execution manifest](execution-manifest.json)

## Matched comparison

G0 uses Gate 34 A's original inner stability normalization and admitted Bear masks. G1 adds the frozen foreground normal objective with a peak coefficient of .005 and cosine decay over zero-based iterations [1000, 20000). Both histories started from the same authenticated initialization, used seed 6033 and the 300k learning-rate horizon, and stopped at 50k. Both passed the fresh 1k roundtrip and matched the archived network SHA-256 `cae6c0abb64e8b2d711189c9edafd65ed2043386f6a81679e9097d943aedd6db` before the intervention. The added loss propagates through SDF gradients and foreground transmittance and opacity. This experiment tests their joint effect.

| Held silhouette across 10 cameras | G0 | G1 |
| --- | ---: | ---: |
| IoU | 95.56% | 94.56% |
| Precision | 97.95% | 98.52% |
| Recall | 97.50% | 95.92% |
| Common scan hits | 342,856 | 337,298 |
| Missing scan foreground | 8,774 | 14,332 |
| Excess foreground | 7,172 | 5,067 |

The denominator is 1,966,080 raster pixels with 351,630 scan hits. G1 removes 2,105 excess hits and loses 5,558 additional reference hits. Its IoU is lower in every camera, by 0.62 to 1.25 percentage points. The representative maps show where support changes and where broad tray depth errors persist. Map errors use paired finite hits. The score table also excludes reference-backfacing normals. [Held comparison maps for cameras 5, 35 and 65](held-surface-errors.pdf) · [All per-camera support and scoring arrays](analysis.json.gz)

### Paired and own-support geometry

Depth is in normalized scan units. Signed depth is scan minus candidate along the held ray, so positive values place the candidate closer to the camera. Signed-normal angle retains surface winding. Paired scoring uses finite hits in scan, G0 and G1, with 335,991 points and 334,070 front-facing normal comparisons. Own-support counts and full median/P90/P95/P99 distributions, including signed depth and threshold counts, are available per region and camera. [Regional errors and denominators](held-regional-geometry.csv)

| Paired region | Common / normal-eligible | Absolute depth median / P95, G0 → G1 | Signed normal median / P95, G0 → G1 |
| --- | ---: | ---: | ---: |
| Whole | 335,991 / 334,070 | .00934 / .15790 → .01117 / .14751 | 6.78° / 79.75° → 6.70° / 79.20° |
| Body | 193,119 / 191,603 | .00403 / .03145 → .00719 / .02902 | 4.76° / 34.42° → 4.86° / 30.99° |
| Floor | 63,071 / 63,071 | .12584 / .17964 → .11754 / .16699 | 4.09° / 26.56° → 3.55° / 26.30° |
| Inner walls | 18,348 / 18,306 | .03354 / .10583 → .02652 / .09292 | 83.55° / 94.97° → 83.57° / 94.48° |
| Rim | 14,284 / 14,284 | .00985 / .01758 → .01504 / .02318 | 21.85° / 59.91° → 24.42° / 55.37° |

The whole-support P99 depth falls from .18677 to .17446, while the median worsens. On the paired body, angles above 45° fall from 4,600 to 3,689, while the P99 rises from 55.44° to 56.20°. On paired inner walls, errors above 45° rise from 15,310 to 15,625 despite the slightly lower P95. Every paired floor depth error exceeds .02 in both arms. The modest floor-normal gain coexists with median signed depth .11754 in G1. These results distinguish local orientation accuracy from surface placement.

| Own region | G0 / G1 common hits | Absolute depth median / P95, G0 → G1 | Signed normal median / P95, G0 → G1 |
| --- | ---: | ---: | ---: |
| Whole | 342,856 / 337,298 | .00941 / .15734 → .01120 / .14742 | 6.85° / 79.38° → 6.74° / 79.13° |
| Body | 198,659 / 193,452 | .00412 / .03174 → .00720 / .02905 | 4.82° / 34.49° → 4.87° / 31.00° |
| Floor | 63,071 / 63,071 | .12584 / .17964 → .11754 / .16699 | 4.09° / 26.56° → 3.55° / 26.30° |
| Inner walls | 18,612 / 18,516 | .03280 / .10549 → .02612 / .09260 | 83.27° / 94.95° → 83.41° / 94.46° |
| Rim | 14,554 / 14,553 | .00994 / .01826 → .01509 / .02340 | 22.11° / 59.84° → 24.61° / 55.33° |

### Tray recess, walls and ridges

The scan has positive rim-minus-floor recess **+.07730** on paired vertical support. The meshes have negative recesses, **−.01747** for G0 and **−.01480** for G1. The .00266 reduction in absolute recess bias is 2.8%, leaving .09210 bias and the wrong sign. The cross-sections show G1's surface moving closer to the reference floor while still spanning the cavity and lowering the rim. The Gate 31 300k curve provides historical context. [Fixed X sections](tray-x-sections-report.pdf) · [Fixed Y sections](tray-y-sections-report.pdf)

| Paired vertical profile | Eligible / scan | G0 | G1 |
| --- | ---: | ---: | ---: |
| Floor absolute elevation error, median / P95 | 7,720 / 7,720 | .08839 / .09140 | .08224 / .08557 |
| Rim absolute elevation error, median / P95 | 1,665 / 1,667 | .00765 / .01027 | .01078 / .01328 |
| Inner-wall absolute elevation error, median / P95 | 503 / 757 | .02547 / .05548 | .02034 / .05029 |
| Inner-wall absolute inclination error, median / P95 | 503 / 757 | 69.39° / 78.27° | 70.32° / 79.06° |
| Floor absolute relief error, P95 | 6,322 / 6,322 | .00099777 | .00099684 |
| Floor absolute relief amplitude, P95 | 6,322 / 6,322 | .00004762 | .00004237 |

Own vertical support misses 253 walls and two rim points in G0, and 247 walls and zero rim points in G1. Both cover all floor points. At the fixed ±.008 stencil offsets, the scan's P95 absolute relief is .00099059. The two meshes retain 4.8% and 4.3% of that amplitude. Signed spatial relief correlations are −.027 and .002 on the same 6,322 stencils. Both measurements and maps show that the scan's ridge pattern remains unresolved. [Floor relief panel](tray-floor-relief.pdf) · [Spatial relief summary](floor-relief-spatial-summary.json)

### Surface distances and extraction

| Measure in normalized scan units | G0 | G1 |
| --- | ---: | ---: |
| Candidate → scan, median / P95 / P99 | .00590 / .08044 / .08798 | .00614 / .07538 / .08220 |
| Scan → candidate, median / P95 / P99 | .00510 / .03303 / .04064 | .00567 / .02330 / .03314 |
| Symmetric mean L1 | .01225 | .01102 |
| F-score at .005 / .010 / .020 | .4740 / .6596 / .8022 | .4280 / .6952 / .8684 |

The sampler uses 250,000 points per direction for each mesh. G1 improves larger-error tails in both directions and gains at the two looser tolerances. It loses at the tightest tolerance, consistent with degraded typical distances. This sampled surface completeness improvement coexists with reduced camera-ray recall.

Both 512³ extractions produce one closed component with no open, nonmanifold or inconsistently wound edges. G0 retains 230,912 faces and G1 223,876. Exact float32 cleanup removes eight and four zero-area faces respectively, with all positive-area faces retained. Each raw SDF gate passes 352 eligible samples and all 224 signed orientation checks with zero failures. First-order distance P95 is 9.67e-5 for G0 and 1.00e-4 for G1. These tests assess the extraction’s consistency with its SDF. The regional and surface comparisons measure scan agreement independently. [G0 extraction receipt](original-extract-receipt.json) · [G1 extraction receipt](guided-extract-receipt.json)

## Guidance coverage, gradients and persistence

G1 applied the added loss on 19,000 updates covering 9,728,000 existing training rays. The frozen 80-step coverage sample observes **7,740 eligible rays out of 40,960** (18.90%), equal to all sampled fitting foreground. Six eligible rays have opacity below .1 and zero meet the small-moment flag. The eligibility fraction is measured at those logged steps. Coverage outside the sample remains unmeasured. G0 has zero guided updates. The diagnostics used 37 and 42 component reverse sweeps respectively, within the cap of 49 per arm, with zero added renderer forwards. [Coverage ledger](guided-train-normal-coverage.jsonl)

| G1 zero-based iteration | Coefficient | Weighted SDF gradient norm | Cosine RGB / Eikonal | Cosine mask / opacity | Cosine curvature |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,000 | .005000 | .04453 | +.777 / −.030 | +.037 / −.313 | −.245 |
| 4,999 | .004473 | .01631 | +.272 / +.104 | −.766 / −.737 | −.003 |
| 9,999 | .002707 | .00906 | +.603 / +.083 | −.854 / −.639 | −.099 |
| 14,999 | .000807 | .00225 | +.385 / +.091 | −.313 / −.656 | −.015 |
| 19,999 | 3.42e-11 | 3.45e-11 | −.925 / +.112 | −.961 / −.946 | +.013 |
| 29,999 and 49,999 | 0 | Off | — | — | — |

At onset the weighted RGB, mask and Eikonal norms are .563, .258 and .166 against .0445 for the prior. At 9,999 the prior remains larger than the weighted opacity norm (.000775) and curvature norm (1.29e-7), while pointing against mask and opacity at that probe. The occlusion gradient is zero at these probes, so its cosine is undefined. The last active cosine describes a negligible gradient, and these sparse cosines cannot explain the silhouette loss causally. [G0 native training](original-train-receipt.json) · [G1 native training](guided-train-receipt.json)

| Completed updates | G0 validation PSNR / SSIM | G1 validation PSNR / SSIM |
| --- | ---: | ---: |
| 1k | 17.657 / .4069 | 17.657 / .4069 |
| 15k | 18.559 / .5103 | 18.678 / .5183 |
| 20k | 18.242 / .5029 | 18.232 / .5041 |
| 30k | 18.137 / .4789 | 18.069 / .4773 |
| 50k | 18.203 / .5044 | 18.194 / .5100 |

After 30,000 updates at zero guide weight, the 50k meshes still differ, including the small floor and wall depth gains and the coverage loss. The fixed camera-49 tray preview has a paired direction difference of 4.08° median and 26.69° P95 at 20k, and 3.72°/27.82° at 50k. These are decoded volume-normal JPEG comparisons on joint displayed opacity support, with 4,517 and 4,357 tray pixels respectively. The corresponding previews describe volume-normal directions in the validation image. The 50k geometry comparison establishes terminal differences after shutoff. The evolution of scan-verified geometry before 50k remains unresolved. [Validation trajectories](validation-trajectories.pdf) · [Tray preview sequence](validation-tray-trajectory.pdf) · [Preview identities and metrics](validation-preview-metrics.json)

## Execution and next experiment

All four native phases, offline verification and the tmux host exited 0. Every native container was removed. The run consumed exactly the four fresh owned checkpoint reads, retained the 1k/15k/30k/50k checkpoints, and used no historical checkpoint loads, new StableNormal inference, material optimization, independent reference rendering or retries. Training took **7,559.78 s for G0 and 7,663.42 s for G1** (+1.37%). Each extraction took about 21.1 s. Training peak CUDA allocation was 9.63 GiB in both arms, and host peak RSS was 12.62 GiB and 12.93 GiB. Offline work consumed 3,932,160 held rays, 71,688 tray-profile rays and 1,000,000 distance queries. Raw artifacts, including both meshes, remain at `/home/isavand/paper/evidence/bear-normal-gate37-50k-v2-d0cdf581d5234a95ba722d7551186dd3`. [Verification receipt](verification.json) · [Artifact hashes and paths](execution-manifest.json)

The 150k Gate 34/35 comparisons and 300k Gate 31 likewise retain the tray-depth defect. Those runs supply historical context only. This controlled single-seed 50k screen does not show recovery of the recess or inner-wall orientation. The next highest-value experiment is a matched G0 comparison with one **fitting-only, independently depth-anchored tray constraint**, conditional on authenticating reliable calibrated depth support in the cavity. Keep the held scan evaluation-only and freeze both coverage and error criteria before training. This directly tests the unresolved surface-placement problem. Increasing the normal weight or changing curvature would leave that depth ambiguity in place. No follow-up execution was started. [Gate 34](../../publication_gate34/complete-v3/RESULTS.md) · [Gate 35](../../publication_gate35/complete-v1/RESULTS.md) · [Gate 31 geometry](../../publication_gate31/geometry-v2/RESULTS.md)
