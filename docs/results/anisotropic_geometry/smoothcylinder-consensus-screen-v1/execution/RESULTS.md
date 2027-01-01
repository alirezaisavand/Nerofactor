# Smoothcylinder confidence-weighted consensus orientation screen

The frozen batch completed 50,000 updates, all four mesh captures, and file-only verification. **The frozen verdict is harmful.** After 30,000 updates without supervision, the guided cap was flatter, closer to the reference, and more accurate in held depth and normals than the matched original T-A cap. The sidewall and rim both failed the frozen median-depth non-harm criterion. Retain original T-A as the geometry baseline. The earlier consensus admission failure and intrinsic-normal V2 negative ablation remain intact.

## Matched 50k comparison

Lengths are in scene units. Held angle errors are signed angular differences in degrees. Depth and angle rows are medians across camera-level quantiles on pairwise common support.

| Metric | Original T-A | Guided T-A |
|---|---:|---:|
| Cap signed median height above reference plane | +.02826 | +.01872 |
| Cap central signed median height | +.05367 | +.03934 |
| Cap vertical p95–p05 spread | .04784 | .03611 |
| Cap median absolute axial depth error | .04086 | .02705 |
| Cap p95 absolute axial depth error | .08088 | .05910 |
| Cap median / p95 normal error | 13.75° / 18.76° | 9.72° / 11.96° |
| Sidewall median / p95 axial depth error | .00221 / .00552 | .00389 / .00931 |
| Sidewall p95 normal error | 2.07° | 2.12° |
| Rim median / p95 axial depth error | .00217 / .00892 | .00244 / .00944 |
| Rim median / p95 normal error | 18.02° / 32.83° | 11.04° / 34.03° |
| Held silhouette IoU | 98.746% | 98.841% |
| Camera-5 validation PSNR | 21.575 dB | 21.691 dB |
| Camera-5 validation SSIM | .7575 | .7659 |

Cap median axial error improved 33.8%, and its vertical spread narrowed 24.5%. The remaining positive height bias and central uplift show incomplete recovery of absolute placement. The sidewall median worsened by .00168 against a .000221 allowance. The rim median worsened by .000269 against a .000217 allowance. Rim median angle improved and its tail worsened. Sidewall and rim recall fell by .48 and .79 percentage points, within the separate 2-point guard. Common depth denominators were 1,101,544 cap, 1,109,718 sidewall and 170,336 rim pixels. Normal support was 1,088,680, 1,025,212 and 155,926 respectively.

Across 2,401,912 held reference foreground pixels, misses increased from 11,731 to 18,504 while excess hits dropped from 18,623 to 9,435. The drop in excess explains the higher IoU despite lower recall. Both final shared-policy meshes have one edge-connected component with zero open boundary edges and zero nonmanifold edges. The secondary component at guided 5k was absent at 15k.

## Geometry after switch-off

| Guided checkpoint | Cap signed median height | Cap vertical spread | Cap depth median, own support | Cap normal p95, own support | Silhouette IoU |
|---|---:|---:|---:|---:|---:|
| 5k | −.00803 | .24181 | .02744 | 42.49° | 76.31% |
| 15k | +.01943 | .21419 | .03637 | 21.57° | 88.72% |
| 30k | +.01851 | .03867 | .02708 | 12.26° | 98.29% |
| 50k | +.01872 | .03611 | .02705 | 11.96° | 98.84% |

By 30k, the guided cap had reached nearly its final height and depth error. The 50k result retained that improvement, with slightly lower vertical spread and better full-raster coverage. The large early spread and incomplete support qualify the early medians. The historical control has only a matched 50k mesh in this interval, and the guided run has no 20k mesh. The results therefore establish an endpoint cap benefit after supervision ended and show its stability from 30k to 50k. They do not resolve when the two geometries first diverged or whether supervision directly improved axial placement. The loss constrained orientation, and placement emerged jointly with the existing photometric and SDF objectives.

## Supervision, provenance and cost

Exactly 19,000 updates were eligible for guidance. Of 9,728,000 scheduled training rays, 1,697,045 had a nonzero target weight (17.445%) and 1,696,814 passed renderer mass and coherence checks (17.443%). Only 231 target-bearing rays abstained at those checks. Summed effective confidence was 1,155,928.70, equivalent to an average weight of .681 per eligible ray or .119 per scheduled ray. The 77 frozen probes end at step 19,999. The weighted loss used detached rendering weights, with zero extra SDF queries or optimization beyond the frozen history.

Initialization and the 1k match passed, and ray and CUDA RNG identities matched at all 50,000 updates. CPU RNG identity first diverged at update 20,002, with 29,999 differing updates. The experiment matches the recorded ray and CUDA streams. The source of the CPU RNG difference was not isolated.

The detached batch took approximately **1 h 34 min** from its host start marker to the final exit record. Native training took 5,440.96 s at 7.84 GiB peak CUDA allocation, and extraction took 100.93 s. File-only verification scored 58,320,000 primary rays. All phases exited zero and both native containers were recorded absent at cleanup. The batch used one fresh checkpoint roundtrip and four fresh extraction reads.

The previous 50k proxy is a required first pass. The archived original T-A progress log reached 50k after 1 h 28 min 47 s, and the archived extraction batch spent 76.89 s on all three endpoints combined, with no isolated 50k extraction timing. The existing 89 StableNormal predictions took 81.38 s plus 6.55 s model load. CPU consensus took 47.56 s and about 31.2M proxy casts, followed by 8.39 s target expansion and 59.24 s offline sparse scoring. Building from scratch would therefore take roughly **3 h 6 min plus the proxy extraction and orchestration overhead** at the recorded rates. The matched 50k comparison holds optimizer updates fixed, while the practical pipeline pays for training the proxy before starting the guided history.

The cap gains justify preserving confidence-weighted orientation as a research option. The regional failures and extra proxy pass weigh against adopting this recipe or extending the run. A future placement experiment should distinguish the need for independent depth evidence from the usefulness of orientation cues.

[Geometry, RGB and supervision trajectories](trajectory-and-supervision.png) · [Full geometry scores](geometry-summary.json) · [Execution manifest](execution-manifest.json) · [Offline target admission](../RESULTS.md)
