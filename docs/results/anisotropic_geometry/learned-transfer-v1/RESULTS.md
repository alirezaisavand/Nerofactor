# Learned encodings · fitted-light geometry transfer

**V2 passed all frozen practical criteria.** It improved both pooled descent measures over the matched scalar and archived radial A, stayed within five percentage points of physical-integral C on every light, and met the RGB requirement. V3 width 128 and V4 first order passed pooled improvement and RGB but failed per-light noninferiority. V4 had the lowest pooled RGB error and slightly fewer pooled wrong descents. Its L2 regression rules it out for this pilot.

This result supports V2 native compatibility and gradient-transfer preparation. Its original physical-approximation failure remains in force. The 512 independent final-admission cells stayed unopened. [Native binding and conditional 50k pilot](../../../protocols/SPHERE_V2_NATIVE_PILOT_PROPOSAL.md)

## Paired experiment

All three numeric exports reproduced saved stress values and Jacobians bitwise. The decoder study reused the three Gate 27 lights, two seeds, 2,880 fitting records, 144 features, oracle energy, exact diffuse and held stencils. There were 18 illumination-only histories of 1,000 updates with batch 16. The moment maps were frozen. Initializer, sample tape, decoder recipe and evaluation support matched the archived scalar and analytic controls, so no control was retrained. Archived A shares the tape and oracle-energy setup, with a different initializer fingerprint from the current runtime. C has the same oracle-energy structure. D retains its distinct directional integration route.

| Encoding | Wrong total / 1,728 | Wrong specular / 1,728 | Held linear RGB RMSE |
|---|---:|---:|---:|
| Matched scalar | 496 | 548 | .005976 |
| Analytic first order | 445 | 466 | .005119 |
| Archived radial A | 569 | 562 | .005861 |
| Archived physical-integral C | 275 | 304 | .002575 |
| Archived directional-integral D | 272 | 315 | .002424 |
| **V2 scalar-anchored residual** | **302** | **335** | **.002875** |
| V3 width 128 | 313 | 393 | .002779 |
| V4 first-order anchor with residual | 301 | 326 | .002484 |

All 1,728 off-center stencils resolved in the pooled comparisons. V2 reduced total/specular wrong descent by **11.23/12.33 percentage points** versus matched scalar, **15.45/13.14** versus radial A, and **8.28/7.58** versus analytic first order. Its RMSE was .481× scalar, .490× A and 1.116× C. The frozen pooled rule requires at least five points improvement in both descent measures over scalar and A and RMSE no higher than 1.05× either control.

| Wrong total/specular per 576 stencils | L0 | L1 | L2 |
|---|---:|---:|---:|
| Matched scalar | 86 / 132 | 204 / 217 | 206 / 199 |
| Analytic first order | 69 / 106 | 181 / 184 | 195 / 176 |
| Radial A | 111 / 126 | 228 / 221 | 230 / 215 |
| Physical-integral C | 23 / 54 | 137 / 157 | 115 / 93 |
| V2 | 38 / 47 | 151 / 173 | 113 / 115 |
| V3 width 128 | 23 / 58 | 145 / 170 | 145 / 165 |
| V4 first order | 31 / 54 | 118 / 110 | 152 / 162 |

V2's worst regression against C was **3.82 points** on L2 specular, within the five-point margin. V3's L2 total/specular rates were 5.21/12.50 points worse than C. V4 beat C on both measures under L1 and was 6.42/11.98 points worse under L2. The light-by-light rule distinguishes V2 from V4 despite their similar pooled counts. [Per-light and pooled comparisons](summary.json)

![Held fitted-light descent and RGB comparisons](transfer-comparison.svg)

The L2 nuisance diagnostic profiled shared illumination gain on the original multiview groups. All four eligible group/seed cases resolved and were concordant for every learned and control arm. This gain-only comparison cannot discriminate among the encodings or certify transfer with free material parameters.

## Runtime and next decision

The batch took **82.98 s** on four CPU cores. It used 288,000 illumination-decoder record evaluations and zero teacher directions. Median 512-point CPU appearance forward plus backward was **43.24 ms V2**, 43.93 ms V3, and 50.61 ms V4. V2 took 1.106× original N and .746× project G in its fixture. V2's FP32/FP64 normal-Jacobian P95 was 5.81e-6 and its gauge maximum 1.11e-15. The other two encoders had differences at the same scale. [Performance](performance.json) · [Execution manifest](artifact-manifest.json)

Select V2 for the native compatibility and composited-gradient checks. The CPU-tested binding preserved paired initial state and RNG, held its map frozen, and showed a nonzero anisotropic opening with common scalar gradients. The proposed conditional pilot pairs scalar and tensor forms on the authenticated anisotropic Sphere acquisition and stops at 50k on the original 300k scheduler horizon. Shared material/illumination nuisance and native composited descent are prerequisites. An exact native runtime and execution freeze and separate authorization remain required. This batch launched no GPU work, geometry training or new moment fit.
