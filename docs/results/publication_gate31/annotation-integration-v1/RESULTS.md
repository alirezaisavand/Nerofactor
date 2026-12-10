# Gate 31 Bear independent annotation results · 2026-12-10 UTC

**Bear binary mask admission remains blocked.** The 12 independent manual references are ready, and both historical mask inventories fail the frozen admission gate. The prescribed SAM 2.1 output path contains no directory, completion receipt or launcher logs. Independent image prediction, bidirectional propagation and image/video consensus have no results to score. No inference or reconstruction was launched during this integration.

## Annotation validation

All 12 Labelme 7.11.1 files match the frozen filenames. Each contains one `foreground` polygon and no embedded image, background polygon or hole. Source JSONs and archived photos were preserved. These polygon labels are independent human annotations of the photographed assembly. Fine reflective boundaries remain subject to annotation judgment. Exact synthetic silhouette references remain a separate evaluation source.

The annotation images are 2736×3648. The hash-verified scoring JPEGs are 768×1024. Using the previously authenticated full-frame 16/57 map, the converter evaluates the original continuous polygons at pixel centers on each grid. It records original-grid counts and writes scoring-grid masks directly, without interpolating a binary mask. It unions foreground polygons, then subtracts explicit background or hole polygons when present. It rejects unfamiliar labels and shape types. Each delivered JPEG is closest to the corresponding archived authored JPEG under the fixed in-memory area reduction witness. Matched RGB MAE is 2.65–3.43 eight-bit levels, and the nearest different source is at least 36.37 levels away. Embedded-image identity cannot be checked for these files because `imageData` is null. Source photos, panel photos, JSONs and exported masks are independently hashed in the manifest.

All 12 outputs roundtrip as single-channel 768×1024 PNGs with uint8 values 0 and 255. They contain 2,147,537 foreground pixels combined, with per-view foreground coverage of 14.0–32.3%. Four masks meet a raster edge. There was no smoothing, morphology or refinement. Six focused CPU tests and a full hash replay passed. [Annotation manifest](annotation-manifest.json) · [Manual-mask contact sheet](manual-contact.jpg)

## Historical comparison

Use the frozen pixel IoU, foreground precision and recall, and symmetric boundary F-score at 3.84 pixels. Aggregate values are equal means of the 12 view metrics. Each view must reach .90 IoU, .95 precision, .95 recall and .90 boundary F. The full 86-frame fitting review remains necessary for eventual admission.

| Method | IoU | Precision | Recall | Boundary F | Views passing all |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical explicit | 0.535 | 0.999 | 0.535 | 0.586 | 0/12 |
| Historical SAM alpha | 0.973 | 0.999 | 0.974 | 0.826 | 0/12 |
| Independent SAM 2.1 | Pending | Pending | Pending | Pending | — |
| Bidirectional multiview propagation | Pending | Pending | Pending | Pending | — |
| Image/video consensus | Pending | Pending | Pending | Pending | — |

The explicit masks omit much of the reflective tray, including crops where the tray reaches the raster edge. They miss 1,003,140 reference foreground pixels and add 551 non-reference pixels. Camera 42 is worst for IoU, recall and boundary F. Alpha covers the assembly substantially better and misses 55,499 foreground pixels against 2,104 excess pixels. Its typical mistakes are thin missing bands along the tray rim and around the bear's reflective outline. Alpha fails the boundary criterion on every view despite passing the other three criteria on all views. Camera 97 has the lowest alpha IoU and boundary F. Its high pixel overlap still leaves significant contour error. [Representative error maps](historical-errors.jpg) · [Exact per-view metrics and error counts](historical-scores.json)

| Historical method | Panel stratum | Views | IoU | Precision | Recall | Boundary F |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Explicit | Planned SAM 2.1 anchors | 4 | 0.513 | 0.999 | 0.513 | 0.558 |
| Explicit | Other panel views | 8 | 0.545 | 0.999 | 0.545 | 0.600 |
| SAM alpha | Planned SAM 2.1 anchors | 4 | 0.970 | 0.999 | 0.971 | 0.798 |
| SAM alpha | Other panel views | 8 | 0.974 | 0.999 | 0.975 | 0.840 |

These strata use the frozen SAM 2.1 prompt allocation for matching views. They do not establish the prompt history of either historical inventory.

### Per-image metrics

Each cell lists IoU / precision / recall / boundary F, rounded to three decimals. Rounding does not determine admission.

| Photo | Camera | Historical explicit | Historical SAM alpha |
| --- | ---: | --- | --- |
| 1436.jpg | 1 | 0.521 / 1.000 / 0.522 / 0.549 | 0.970 / 1.000 / 0.970 / 0.774 |
| 1449.jpg | 14 | 0.626 / 1.000 / 0.626 / 0.663 | 0.976 / 1.000 / 0.976 / 0.861 |
| 1451.jpg | 16 | 0.554 / 0.999 / 0.554 / 0.590 | 0.971 / 0.999 / 0.972 / 0.768 |
| 1453.jpg | 18 | 0.521 / 1.000 / 0.521 / 0.563 | 0.978 / 0.999 / 0.979 / 0.830 |
| 1463.jpg | 28 | 0.684 / 1.000 / 0.684 / 0.707 | 0.973 / 0.999 / 0.973 / 0.856 |
| 1474.jpg | 39 | 0.488 / 1.000 / 0.488 / 0.551 | 0.978 / 1.000 / 0.978 / 0.861 |
| 1476.jpg | 41 | 0.473 / 1.000 / 0.473 / 0.555 | 0.973 / 0.998 / 0.975 / 0.815 |
| 1477.jpg | 42 | 0.462 / 1.000 / 0.462 / 0.508 | 0.974 / 0.998 / 0.975 / 0.800 |
| 1491.jpg | 56 | 0.539 / 0.999 / 0.539 / 0.598 | 0.968 / 0.998 / 0.970 / 0.840 |
| 1504.jpg | 69 | 0.607 / 0.998 / 0.608 / 0.630 | 0.973 / 0.999 / 0.975 / 0.873 |
| 1517.jpg | 82 | 0.467 / 1.000 / 0.467 / 0.595 | 0.971 / 0.999 / 0.973 / 0.882 |
| 1532.jpg | 97 | 0.472 / 0.998 / 0.472 / 0.521 | 0.965 / 0.999 / 0.966 / 0.747 |

## Readiness decision

**Execute the frozen SAM 2.1 comparison before selecting a mask strategy.** Historical alpha is the stronger historical baseline, but neither inventory qualifies for binary supervision. Keep limited targeted corrections contingent on the first-pass results and confined to independently diagnosed failure regions. If uncertainty remains widespread after that comparison, retain the confidence-aware supervision proposal. No evidence here justifies adopting a trimap method immediately or changing the original Gate 22 objective.

Run the existing file-only scorer with the directory recorded in the manifest after a complete inference seal exists:

```bash
python3 -B tools/gate31_segmentation_batch.py score \
  --annotations /home/isavand/paper/data/bear_manual_annotations/masks \
  --destination /home/isavand/paper/evidence/bear-gate31-independent-scoring.json
```

The manual masks remain scoring-only. The 300k/10k reconstruction recipe stays provisional, and the frozen acquisition, thresholds and G/A implementation remain intact. [Frozen protocol](../../../protocols/MULTIVIEW_SEGMENTATION_GATE31_V1.md)
