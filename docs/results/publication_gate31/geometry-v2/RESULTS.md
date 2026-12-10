# Gate 31 V2 · Bear geometry and compatibility stop

**FIX AND PROCEED with a separately approved remaining-work execution.** Bear geometry completed 300,000 updates, passed its frozen numerical and fitting-support gates, and was evaluated against the released scan. The full practical G→A result remains incomplete. The compatibility worker stopped on a missing configuration key before its first independent integration or shader call. Final-Ambient-Joint never started. [Geometry verification](geometry-verification.json) · [Host and native artifacts](execution-manifest.json)

## Fixed-endpoint geometry

The released scan and reconstructed mesh were evaluated in the as-issued normalized frame. Whole-surface distances use 250,000 deterministic area-sampled points per mesh and closest-triangle distances. The held evaluation uses closest intersections on all ten 384×512 cameras. Signed normal angles use front-facing scan hits and a single fixed sign correction for the reconstructed face winding. The historical alpha is a held photo evaluation region. The geometry silhouettes in this report come from scan intersections. [Protocol](../../../protocols/BEAR_PRACTICAL_GATE31_V2.md) · [Complete numeric results](geometry-results.json)

| Whole-surface direction | Mean | Median | p95 | p99 |
| --- | ---: | ---: | ---: | ---: |
| Accuracy, reconstruction to scan | 0.01554 | 0.00355 | 0.08015 | 0.09059 |
| Completeness, scan to reconstruction | 0.00924 | 0.00294 | 0.04215 | 0.05116 |

The symmetric mean distance is 0.01239 normalized units. The F-scores at 0.005, 0.010 and 0.020 are respectively 59.65%, 69.31% and 78.28%. At 0.020 the area-sampled precision and recall are 74.36% and 82.64%.

Across 1,966,080 held pixels, the scan has 351,630 hits and the reconstruction has 348,121. There are 342,684 shared hits, 8,946 missing hits and 5,437 excess hits. Pooled silhouette IoU is 95.97%, precision is 98.44%, and recall is 97.46%. Signed scan-minus-reconstruction depth has a median of −0.00152 and a mean of +0.03419. Absolute same-ray displacement has median/p95/p99 of 0.00512/0.16120/0.19108. The normal comparison uses 340,740 eligible pixels after excluding 1,944 back-facing scan intersections. Signed normal angle median/p95/p99 is 4.67°/80.18°/94.30°. The displacement tail above 0.020 affects 108,248 shared pixels (31.59%). Angles above 45° affect 43,304 eligible pixels (12.71%). [Geometry overview](bear-held-comparison.pdf) · [Support, depth and normal maps](held-support-depth-normal-errors.pdf)

| Held camera | Silhouette IoU | Missing / excess | Absolute displacement p95 | Signed normal median / p95 |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 96.49% | 1,286 / 271 | 0.18997 | 4.42° / 81.84° |
| 15 | 96.03% | 1,448 / 327 | 0.17460 | 4.94° / 82.10° |
| 25 | 96.05% | 1,462 / 360 | 0.16673 | 4.42° / 78.26° |
| 35 | 96.03% | 734 / 716 | 0.15284 | 4.50° / 79.46° |
| 45 | 95.68% | 1,132 / 825 | 0.12815 | 4.67° / 78.78° |
| 55 | 95.89% | 504 / 588 | 0.14501 | 4.51° / 78.94° |
| 65 | 95.93% | 834 / 608 | 0.12351 | 4.92° / 80.83° |
| 75 | 95.92% | 384 / 547 | 0.13110 | 4.62° / 79.49° |
| 85 | 95.65% | 738 / 625 | 0.11317 | 5.16° / 80.59° |
| 95 | 95.84% | 424 / 570 | 0.12696 | 4.62° / 79.19° |

The illustrative views show large positive depth error across the tray interior where the reconstructed surface lies closer to the camera than the scan. The scan resolves a recessed tray with ridges and steep inner walls. The reconstructed tray has a flatter top, with the largest normal discrepancies around the inner rim. The bear body is closer in those views, with localized errors around occluded details. The displacement and normal tails occur on rays with both surfaces present. Outer-contour undercoverage alone cannot account for them. The figures support a local surface-shape limitation, while the independent effects of reflective appearance, image evidence, mask supervision and optimization remain unresolved.

## Topology, fitting support and training

The single 512³ raw-SDF extraction produced one edge-connected component with 120,310 vertices and 240,616 faces, zero open boundary edges and zero nonmanifold edges. Exact float32 cleanup merged two coincident coordinates and removed four zero-area faces. All 352 SDF witnesses were eligible, with zero interior or signed normal failures. These checks establish an internally valid surface. They do not measure fidelity to the recessed scan geometry. [Extraction receipt](geometry-extraction.json)

The 86 fitting images contribute 67,633,152 raster pixels. The handoff contains 12,642,236 positive-facing fitting observations, including 126,087 reconstructed hits outside the admitted masks. There are 59,392 missing mask pixels and zero nonpositive traced hits. Fitting-mask precision is 99.00%, recall is 99.53%, and IoU is 98.54%. The original handoff used the 0.90 precision and recall floors. All 86 counts, the 24 validation compatibility pixels and the deterministic intended index stream were replayed from saved evidence. A completed 5.12M-exposure material history would average 0.405 passes over this pool. Actual material exposures and passes are zero. [Handoff](geometry-handoff.json) · [Per-camera fitting support](geometry-results.json)

Training passed the native 1k lifecycle gate and completed 300 validation and periodic-save events. Camera 49 validation PSNR was 17.33 dB at 1k, 18.77 at 15k, 18.91 at 30k, 18.53 at 50k and 18.35 at 300k. It peaked at 19.13 dB at 44k. Endpoint SSIM was 0.5081. The fixed 300k endpoint was retained. The mask coefficient reached 1.0 at 30k. The foreground and background mask terms averaged 0.03315 and 0.05649 over logged steps in the first 1k updates and 0.000981 and 0.002332 in the last 1k. Falling mask terms and high fitting silhouette scores coexisted with substantial held interior geometry errors. [Validation CSV](geometry-validation.csv) · [Training trajectories](geometry-trajectories.pdf) · [Native training receipt](geometry-training.json)

## Execution and next step

| Phase | Wall time | Work and disposition |
| --- | ---: | --- |
| Geometry train | 12 h 57 min 44 s | 153.6M training rays and 24.576B final sample slots. 14.746M validation rays and 2.359B validation slots. Peak CUDA allocation 9.39 GiB and host RSS 13.14 GiB. |
| Geometry extraction | 57.68 s | One raw grid of 134,217,728 points, one extraction, 1,056 raw-SDF witness evaluations, 352 gradient points and 67,682,304 fitting/validation trace rays. Peak CUDA allocation 0.77 GiB and host RSS 6.47 GiB. |
| Compatibility | 3.55 s | Exit 1 before independent integration or any native shader call. Peak memory figures were unrecorded at this failure boundary. |
| File-only geometry evaluation | 13.75 s | 250k samples per mesh and 3,932,160 closest-hit ray casts. No checkpoint reads or new material evaluation. |

The original host recorded geometry exits of 0 and a compatibility and host exit of 1. All three native containers were recorded absent. The original full-batch verifier was never reached. The separate geometry-only verifier checked both native geometry receipts, selected and retained checkpoint hashes, the saved SDF witness counts, exact handoff files, the original fitting-support and index inventories, and the fixed-frame geometry evaluation. Original receipts remain unchanged. The only owned checkpoint loads were the authorized geometry reads at 1k and 300k. [Launch witness](launch-witness.json) · [Compatibility traceback](compatibility-console.txt) · [Separate verification](geometry-verification.json)

The Bear adapter requested `f['work']['compatibility_native']`. The frozen budget is under `f['work']['compatibility']`, and the inherited compatibility receipt expects its two native counters, `shader_calls` and `shadow_rays`. The independent direction counters are already enforced by the same phase budget. This is a dispatch error. Material compatibility remains unmeasured. There are no held appearance, inferred material, illumination or relighting results for Bear V2.

The smallest next task is to bind the two native counters from the frozen compatibility work dictionary, exercise the actual adapter and receipt path in a focused CPU test, and propose a separately authorized continuation using the authenticated mesh and all 12,642,236 saved fitting observations. Run compatibility first. If it passes, complete the original fixed-budget Final-Ambient-Joint and held appearance phases. Preserve the scan-observed tray limitation when interpreting the candidate and keep measured material or lighting truth out of the real-Bear claims. Reuse the completed geometry and keep segmentation closed. Chart, NeRO and geometry variants remain deferred.
