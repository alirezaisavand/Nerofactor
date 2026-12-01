# Gate 16 v1 — Step-0 illumination-map numerical stop

**FIX AND PROCEED.** Final-Chart passed the native rotated-L2 compatibility check and both paired tensor admissions. It stopped on the relative L2 criterion for the step-0 illumination preview. No optimizer updates or checkpoint roundtrips occurred. Final-Ambient and independent held rendering remained unstarted. The original run and failure receipt are preserved. [Frozen protocol](../../../protocols/BELL_TENSOR_DIRECTIONAL_GATE16_V1.md) · [Native receipt](failed-native-receipt.json) · [Launcher error](Final-Chart-console.txt).

## Illumination-map check

The map audit compared the native analytic L1, which uses a matrix-vector dot product, with the independent analytic implementation, which uses elementwise products and a reduction. Both evaluations took place in FP32. The original maximum absolute RGB limit was 2e−5 and the relative L2 limit was 2e−6. The pair's maximum absolute difference passed and its relative L2 exceeded the limit by 10.1%.

The file-only evaluation recomputed analytic radiance from the frozen light definitions at all 32,768 saved directions. It rounded the directions to FP32 exactly as in the native export, then promoted those same inputs to FP64 without renormalization. Both saved maps independently met the original limits against the FP64 L1 evaluation. Errors relative to other candidate lights were much larger.

| Saved value vs. comparison reference | Maximum absolute RGB difference | Relative L2 | Original limits |
| --- | ---: | ---: | --- |
| Native vs. saved independent FP32 L1 | 1.979e−5 | 2.203e−6 | Relative L2 fails |
| Native vs. independent FP64 L1 | 1.469e−5 | 1.665e−6 | Pass |
| Saved independent FP32 L1 vs. independent FP64 L1 | 1.462e−5 | 1.953e−6 | Pass |
| Native vs. historical construction light | 3.399 | 1.108 | Fail |
| Native vs. original broad light | 3.329 | 1.645 | Fail |
| Native vs. reserved third light | 3.329 | 1.726 | Fail |

The discrepancies are consistent with FP32 dot-product roundoff amplified by the 64th-power lobes. The saved native map agrees with the intended rotated L2 at the original audit precision. The evidence does not suggest that the shader used its construction light or a different experimental light. The independent FP64 comparison is a diagnosis of a saved artifact. It leaves the frozen FP32-pair failure in force. [Numerical replay](illumination-diagnosis.json) · [Map discrepancy figure](illumination-map-numerics.pdf).

## Verified extent of execution

- The exact Final-Chart construction fingerprint passed. The native paired initialization witness had maximum world-Q difference 1.67e−16, identical RGB components and identical scalar predictions.
- The paired BRDF, proposal density and material-gradient admission passed for the two representation siblings. The file-only replay verified the saved diffuse, specular, half-vector, reflected-vector, NDF and PDF arrays under the original tolerances.
- Rotated-L2 compatibility against the archived Gate 15 FP64 target passed at the fixed 24 validation points, with pooled relative L2 .00977 and adequate empirical precision. The saved capture matches the archived camera-58 target rows.
- Final-Chart wrote 128 step-0 material and draw inventories, covering the frozen 506,669 observation rows. The illumination failure occurred before step-0 evaluation finalization. The receipt has no completed saved endpoint and no optimization records.
- The failed native phase took 170.29 s and used 8,522 shader calls, 6,227,202,048 shadow slots, two tensor-admission predictor calls and two tensor-admission reverse sweeps. The launcher returned 1 and confirmed the owned container was absent. The post-failure artifact inventory records 3,218 files and 314,520,200 bytes. [Publication manifest](publication-manifest.json).

Neither learned material recovery nor a held representation comparison is available from this run. The verified Gate 15 results remain the recipe-level reference.

## Smallest correction

Use an independent FP64 calculation for the illumination-map audit on the actual FP32 input grid, with the original absolute and relative limits. Keep the native FP32 lighting path, renderer, data, objectives, and both training and held budgets unchanged. First exercise the proposed comparison on the saved failed map and on wrong-light controls. Record separate native and independent precisions in the resulting audit. Prepare a versioned freeze and obtain separate approval for the still-unstarted matched optimization and held evaluation. The reserved third illumination remains absent from training.
