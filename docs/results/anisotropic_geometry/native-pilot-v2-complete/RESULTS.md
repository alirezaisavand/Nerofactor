# Sphere V2 paired geometry pilot at 50k

**Frozen early screening decision: promising.** T-A reduced normalized symmetric surface error by **20.8%** and improved held silhouette IoU by **0.510 percentage points** relative to the matched I-A arm. The surface-error gain cleared the frozen threshold. Neither arm crossed the frozen localized inward-deformation threshold in the surface samples. This is a single matched seed at 50k on the authenticated anisotropic Sphere acquisition. Later geometry remains unmeasured by this pair. [Numerical results](metrics.json) · [Execution manifest](execution-manifest.json)

## Native admission and work

All six admission predicates passed. The scoped FP32 CPU/CUDA check had maximum feature and first-derivative differences of 1.12e-7 and 2.35e-6 over six cases, with finite curvature. The paired render/backward replay had zero recorded discrepancy in all three arms. The maximum AD/FD residual as a fraction of its allowed tolerance was .685 for total and .810 for specular. The texture witness had zero maximum error. Profiled wrong descents dropped from 2/6 to 1/6 for both total and specular, driven by one L1 group. Both arms had 0/6 wrong descents at fixed nuisance. Six of twelve groups failed the reference direction floor for each native summary. Held display-space RGB RMSE for the native probe fell from .01659 to .00688. The CPU own-mass probe retained 2/12 versus 1/12 profiled wrong descents. The controlled probe is separate from the validation and geometry metrics of the learned models.

| Native render + backward | Median | Time relative to NeRO | Peak allocated / reserved |
|---|---:|---:|---:|
| Original NeRO | 77.27 ms | 1.000× | 5.96 / 6.65 GiB |
| I-A | 92.08 ms | 1.192× | 6.39 / 7.29 GiB |
| T-A | 92.53 ms | 1.197× | 6.36 / 7.27 GiB |

The probe took 40.86 seconds for 165 calls and 5,907,840 final sample slots. Training took 89.59 minutes for I-A and 90.46 minutes for T-A, with 7.84 GiB peak GPU allocation per arm. Each arm completed exactly 50,000 updates and ten scheduled validations. Per arm, training and validation processed 25,600,000 and 729,000 rays and 4,096,000,000 and 116,640,000 final sample slots, respectively. Extraction took 33.91 and 33.69 seconds and used one 512³ SDF grid per arm. CPU scoring took 74.14 seconds for 583,200,000 primary ray slots, 4,718,592 distance queries and 14,917,184 numerical triangle tests. All eight host phases and the top-level host exited with code zero.

## Training and matched sampling

Validation PSNR peaked at 32.69 dB for I-A and 32.15 dB for T-A at 30k. At the fixed 50k endpoint, PSNR was 29.64 dB for I-A and 29.36 dB for T-A. The saved 50k training-batch RGB loss was .04279 and .04180, respectively. The lower endpoint validation PSNR for T-A coexists with its improved mesh scores. [Training and held-view errors](training-and-held-errors.svg)

Both arms used seed 6033 and the same initialization fingerprint. All 50,000 main ray-batch hashes and CUDA RNG hashes matched. The CPU RNG witness differed on 29,999 updates, beginning at 20,002. The retained records establish the point of divergence and exact main ray pairing. The cause of the CPU RNG divergence was not isolated.

## Held geometry and localized errors

The shared-policy scores define the decision. The official-policy meshes give identical values for the metrics below. Distances are in scene units except for the normalized symmetric score. The depth and normal percentiles summarize ten per-camera percentiles with the median across cameras. All common-support scores use the same 3,383,185 matched pixels, and all matched normals qualified for orientation.

| Metric | I-A | T-A |
|---|---:|---:|
| Normalized symmetric surface distance, two seeds | .00118265 / .00118415 | .00093685 / .00093684 |
| Normalized fitting-visible symmetric distance, first seed | .00119261 | .00085361 |
| Predicted-to-reference distance p95, first seed | .004781 | .003438 |
| Reference-to-predicted distance p95, first seed | .004747 | .003382 |
| Common-support absolute axial depth, median / p95 | .002292 / .010772 | .001449 / .006083 |
| Common-support signed normal error, median / p95 | 1.657° / 6.574° | 1.382° / 2.960° |
| Held silhouette IoU | 98.887% | 99.396% |
| Held false-positive / false-negative pixels | 32,911 / 5,235 | 14,708 / 5,861 |
| Radial inward deviation at least .01 | 0 / 262,144 samples | 0 / 262,144 samples |

The first-seed normalized distance improvement was .00024580 against a frozen .00011827 margin. The summed two-seed repeat allowance was .00000151. Relative to I-A, T-A improved the silhouette mostly by reducing false positives, with 626 additional false negatives. Both shared meshes were single closed components. T-A narrowed the radial deviation distribution, with signed radial standard deviation falling from .002397 to .001772. Neither arm had sampled inward deviations of .01 or more, so the result leaves prevention of the historical 150k localized defect unresolved. [Camera 10](camera-10-held-comparison.webp) · [Camera 60](camera-60-held-comparison.webp)

The owned artifacts contain geometry fields and rendered validation previews. They contain no spatial export of tensor eigenvalues or orientations. Learned anisotropy distributions and their association with reconstruction error are therefore unmeasured.

## Continuation evidence

Both 50k endpoints passed their frozen checkpoint loads and preserve the model, Adam state, next absolute iteration, original 300k scheduler horizon, composed ray order and cursor, CPU/CUDA/Python/NumPy RNG state and loader counters. The natural model and Adam check at 1k passed in both arms. The file-only audit verified both checkpoint hashes and their continuation sidecars. Exact successor replay at 50k remains a separate prerequisite for continuation.
