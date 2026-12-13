# Gate 36 · StableNormal feasibility on Bear and Bell

**PROCEED with a targeted normal-supervision study, subject to confirming the full-model coordinate convention.** In the frozen Bear comparison, StableNormal supplies strong local orientation evidence for the recessed tray walls that is missing from the Gate 34 A and Gate 35 D surfaces. On shared wall pixels its median error is **15.11°**, versus **77.15°** for A and **76.70°** for D. A and D remain substantially more accurate on the Bear body and have lower pooled tray-floor normal errors. Bell shows measurable sensitivity to illumination at identical pixels. These results support testing a temporary auxiliary prior with limited support while retaining the original curvature loss. [Bear comparison panels](bear-comparison.pdf) · [Bell comparison panels](bell-comparison.pdf) · [Pooled metrics and counts](pooled-normal-metrics.csv) · [Per-camera and per-pair metrics](evaluation.json)

## Execution and admission

The original V2 A100 phase ran 31 forwards and sealed 30 fitting predictions. The Bell camera 0 L0 replay exactly matched all 49,152 components and 16,384 validity flags. The maximum component difference and all replay angular quantiles were zero. All 8,192,000 raw model-coordinate vectors in the 30 first-pass arrays were finite and valid, including background. Prediction took 46.25 s wall time, including 8.18 s model setup and 27.19 s summed over all calls. Median first-pass latency was 0.882 s (Bear 0.821 s, Bell 0.883 s). Peak PyTorch memory was 8.92 GiB allocated and 10.17 GiB reserved. [Accepted inference record and per-image timing](../failed-evaluation-v2/RESULTS.md) · [Replay receipt](../failed-evaluation-v2/replay.json)

The separate CPU continuation verified the original commit, freeze and authorization, the input identities, receipt and replay arrays, and all 30 prediction hashes. It fed verified copies to the unchanged scorer in a fresh root. The process excluded the inherited Anaconda site-packages from its import path, retaining NumPy 2.2.6 and Open3D 0.19.0. An analytic triangle exercised the same mesh loading, raycasting and signed-facing functions with five rays. Three rays hit at distances 1, 2 and 3, two missed and one back face was excluded from signed-facing scoring. The CPU process exited **0** after 28.14 s wall time, of which 25.30 s was scoring and panel generation. It used four CPUs, 23,592,960 Bear closest-hit rays and 5,577 mutual-visibility rays, with zero new model forwards. The fresh directory totaled 79,781,525 bytes. A post-run hash check verified that the original sealed inference and failure artifacts remained intact. [Continuation and environment identities](continuation.json) · [Analytic witness](analytic-smoke.json) · [Work and completion receipt](completion.json) · [Output manifest](evaluation-manifest.json)

## Bear · Tray orientation and body accuracy

The scan and calibrated fitting masks supply 1,518,514 eligible signed pixels from 7,864,320 raster pixels across ten views. The mask-only and scan-only exclusions are 25,745 and 48,827 pixels, respectively. A further 10,065 mask-and-scan pixels face away under the reference convention. Own support covers 1,518,514 pixels for StableNormal (100%), 1,508,426 for A (99.34%) and 1,514,456 for D (99.73%). Their intersection is 1,507,635 pixels (99.28%). A and D normals come from their same-pixel closest hits, which can lie at different depths from the scan. The common-support results therefore include errors from intersecting the wrong surface as well as local normal errors.

| Scan region | Common / eligible | StableNormal med / p90 / p95 | Gate 34 A med / p90 / p95 | Gate 35 D med / p90 / p95 |
| --- | ---: | ---: | ---: | ---: |
| Whole | 1,507,635 / 1,518,514 | 15.06 / 38.48 / 50.26 | 5.19 / 56.41 / 79.71 | 4.62 / 56.09 / 79.24 |
| Inner walls | 72,350 / 73,679 | 15.11 / 41.73 / 51.59 | 77.15 / 92.18 / 93.89 | 76.70 / 92.34 / 93.99 |
| Tray floor | 285,105 / 285,105 | 10.83 / 27.04 / 34.45 | 3.93 / 20.87 / 26.15 | 3.92 / 20.86 / 26.14 |
| Tray rim | 69,386 / 70,075 | 18.62 / 38.75 / 44.95 | 19.02 / 48.73 / 55.63 | 19.14 / 48.96 / 56.07 |
| Bear body | 843,948 / 851,339 | 15.53 / 40.21 / 53.83 | 3.67 / 11.36 / 17.62 | 3.15 / 9.86 / 15.18 |
| Ambiguous or other | 236,846 / 238,316 | 18.90 / 43.98 / 57.69 | 46.77 / 85.09 / 89.88 | 48.16 / 84.89 / 89.59 |

All angles are signed-normal errors in degrees. On shared inner-wall support, StableNormal has 5,717 errors above 45° and 185 above 90°. A has 51,356 and 13,352, and D has 49,266 and 13,432. StableNormal reduces wall median, p90 and p95 against both meshes in all ten individual views and lowers whole-object p95 in all ten. Conversely, its shared body counts above 45° and 90° are 64,425 and 10,743, versus 10,534 and 3,372 for A and 9,056 and 3,235 for D. The same pattern holds on own support. For example, the inner-wall medians are 15.19° on 73,679 pixels for StableNormal, 77.06° on 72,512 for A and 76.55° on 72,633 for D. Its own-support wall p95 is 51.69°, compared with 93.88° and 93.98°. The linked table includes every region's support, quantiles and tail counts on both scopes. [All pooled scopes](pooled-normal-metrics.csv) · [Per-camera metrics](evaluation.json)

The camera 21, 40, 44 and 60 panels show coherent orientation bands along the bowl walls and across the parallel floor ridges. A and D have much flatter tray normal fields, with high errors tracing the scan's inner walls and ridges. StableNormal resolves some of those local orientation transitions while its floor also shows broader tilts and residual bands. The pooled floor metric includes flat areas and has no separate ridge-specific cohort. The rims are often coherent, but their p95 benefit is view dependent and camera 94 remains difficult. On the reflective body, camera 21 shows isolated normal islands on the head and torso absent from the scan. Camera 44 shows a bright error patch at the snout and a body p95 of 84.49°, versus 16.74° for A and 14.36° for D. The spatial coincidence with reflective image structure is consistent with appearance-driven errors. The photographs alone cannot isolate the cause. Useful wall normals also leave open the absolute recess depth and the 3D alignment of the wall and floor. [Bear normals and signed error panels](bear-comparison.pdf)

## Cross-view agreement

Ordered neighbouring fitting views were linked using reference-surface points. The denominator first requires the projected point to be in-frame, reference-facing and verified visible by the closest-hit ray. Scoring also requires valid source support and four supported target interpolation corners. These are prediction-to-prediction angles in world coordinates and measure consistency independently of the scan-relative accuracy table.

| Panel | Sampled | Projected and front-facing | Mutually visible | Scored | Med / p90 / p95 | >45° / >90° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bear | 4,602 | 2,867 | 2,259 | 2,014 (89.15%) | 18.83 / 52.36 / 69.61 | 261 / 36 |
| Bell L0 | 4,351 | 2,710 | 2,422 | 2,087 (86.17%) | 14.92 / 48.51 / 52.94 | 307 / 1 |
| Bell L1 | 4,351 | 2,710 | 2,422 | 2,087 (86.17%) | 14.43 / 37.35 / 43.16 | 75 / 1 |

Bear's pairwise medians range from 13.25° to 26.84°. The 81→94 pair has a p95 of 89.52° on 98 of 117 mutually visible anchors. The frozen cross-view panel pools regions, so it leaves wall-specific consistency unresolved. Bell L1 improves the pooled cross-view tail with the same scoring denominators, although the 66→82 median rises from 7.96° to 13.65°. [All pair counts and quantiles](evaluation.json)

## Bell · Absolute accuracy and paired illumination sensitivity

The ten 128² fitting cameras contribute 40,428 foreground observations out of 163,840 raster pixels per light. Both lights have complete support on that foreground, with exact same-pixel pairing and the same per-camera RNG seeds. The table reports absolute error against analytic reference normals alongside the angle between the L0 and L1 predictions. The frozen directional L1 and broad L0 differ in illumination content and radiometry.

| Frozen cohort | Scored per comparison | L0 med / p90 / p95 | L1 med / p90 / p95 | Paired change med / p90 / p95 |
| --- | ---: | ---: | ---: | ---: |
| Whole | 40,428 | 17.36 / 37.64 / 47.58 | 16.92 / 27.22 / 32.04 | 5.70 / 23.62 / 28.61 |
| Weak width gap ≤ .05 | 1,854 | 19.89 / 48.29 / 53.91 | 17.07 / 23.25 / 25.07 | 4.90 / 33.75 / 36.23 |
| Strong width gap ≥ .30 | 29,229 | 16.95 / 33.93 / 44.81 | 17.31 / 27.48 / 32.18 | 5.88 / 21.55 / 24.75 |
| Grazing cosine ≤ .30 | 2,925 | 16.27 / 50.25 / 59.28 | 14.27 / 38.55 / 45.01 | 6.92 / 27.22 / 37.70 |
| Metallicity ≥ .50 | 0 | — | — | — |

L1 lowers whole-panel p95 from 47.58° to 32.04° and reduces errors above 45° from 2,610 to 745, while the number above 90° rises from 21 to 70. At cameras 54 and 109, L0 shows broad spatial error across the bell body that shrinks under L1. The thin handle and its junction retain concentrated errors in several views. Camera 54 has a paired median change of 21.50°, versus 2.90° at camera 0. Both aggregate and view-specific behaviour matter at the native 128² resolution. Upsampling inside the model cannot restore lost image detail. The weak width-gap group has a lower median paired change than the strong group and a larger tail. Region, view, incidence and material covary, and the grazing cohort can overlap the width cohorts. The empty frozen metallicity cohort supports no metal-specific estimate. These findings describe associations within this scene. An anisotropy-specific causal test would require matched acquisitions varying anisotropy while holding the surface, view and illumination fixed. [Bell normals and signed error panels](bell-comparison.pdf) · [Cohort and tail counts](pooled-normal-metrics.csv)

## Coordinate convention and next experiment

The original scoring conversion was applied throughout. It maps StableNormal's model-frame axes with the three frozen sign changes and the calibrated camera rotation. The independent Turbo convention evidence remains supportive. The full refinement output still lacks an independent calibrated convention witness, so the absolute StableNormal angles are provisional. No axis choice was fitted to Bear or Bell scores. Raw model-coordinate arrays and masks remain in the original sealed V2 directory. [Frozen convention and evidence](../../../protocols/STABLENORMAL_FEASIBILITY_GATE36_V2.md)

After independently confirming the full-model convention, run one **matched 50k Bear screening pair** of the existing SDF recipe with and without a temporary auxiliary StableNormal loss. Preserve initialization, seed, camera split, mask, opacity, curvature and all other schedules. Freeze a single fitting-only reliability rule and annealing window before training, limiting support to directions corroborated across views and avoiding broad supervision of the mature body. Use scan regions for evaluation only. Compare tray-wall accuracy, recess depth, floor relief, rim and body tails at shared support and report visibility and missing/excess coverage. The weaker StableNormal body scores and broad agreement tails argue for limited influence. The wall comparison justifies the controlled test while the unresolved depth and cross-view reliability preclude replacing curvature or claiming better final reconstruction from a 50k screen. No geometry training was started.
