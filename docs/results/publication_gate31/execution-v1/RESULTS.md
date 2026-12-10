# Gate 31 practical multiview segmentation

**Recommendation: make one targeted RGB-only correction to camera 36, then consider binary bidirectional masks for Bear under an explicitly revised admission policy.** No strategy passes the complete frozen binary gate. Bidirectional propagation scores best on the independent Bear panel, with mean IoU .9781 and a median symmetric contour distance of 1.41 pixels. Five views miss the frozen boundary F-score floor. Separately, the full fitting-inventory review revealed a localized structural failure at camera 36. That frame is outside the manual panel. Repairing the visible tray omission is better motivated than optimizing the five smaller contour disagreements against the annotations. No correction, reconstruction or additional inference was executed.

## Execution and evidence

One authorized run at `0a37b1b07d9e700e2aaaecf40775aba4d3c9800e` executed the unchanged hash-bound launcher in detached tmux on A100 GPU 0. It exited 0 with 108 independent predictions, 27 video states, 211 input frames, 211 returned frames, 49 anchor prompt calls and two public SAM 2.1 model loads. Zero retries were needed. The file-only scorer verified all 979 sealed artifacts. The 12 manual mask hashes matched their committed manifest. Manual labels, synthetic truth and SfM labels were used in scoring only. [Authorization](authorization.json) · [Execution receipt](execution.json) · [Native seal](run-seal.json.gz) · [Native console](native-console.txt.gz)

The batch took 135.2 seconds of native wall time, with 2.53 GiB peak CUDA allocated, 2.95 GiB peak CUDA reserved and 2.46 GiB host peak RSS. Bear accounted for 108.5 seconds including saving arrays and overlays, with 36.2 seconds in video model calls and 12.1 in the image route. Bear used 12 prompted input frames across 6 blocks for 86 fitting photos. The same frozen boxes and points seeded both directions. No measured human prompt-authoring duration is available. The 12 separate polygon annotations provided scoring references and required no inference interaction. Scored Bear subsets have four anchor views and eight unprompted views.

## Bear under the frozen criteria

Scores are equal-view means across 12 independent manually drawn polygon references. The 768×1024 images have a 3.84 px boundary tolerance under the frozen 0.3%-of-diagonal rule. Binary admission floors are .90 IoU, .95 foreground precision, .95 foreground recall and .90 boundary F **on every reference view**, with full-inventory review also required. Exact per-view values, foreground counts, drift signals and cohort means are archived for every scene. [Primary scoring output](primary-scores.json.gz) · [Exact per-view CSV](per-view.csv) · [All 86 fitting views](bear-contact-sheets.pdf)

| Method | IoU | Precision | Recall | Boundary F | Passing all floors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical explicit | 0.535 | 0.999 | 0.535 | 0.586 | 0/12 |
| Historical SAM alpha | 0.973 | 0.999 | 0.974 | 0.826 | 0/12 |
| Independent SAM 2.1 | 0.587 | 0.826 | 0.589 | 0.452 | 2/12 |
| Bidirectional | 0.978 | 0.998 | 0.980 | 0.898 | 7/12 |
| Consensus | 0.978 | 0.998 | 0.979 | 0.893 | 7/12 |

| Method | Missing foreground px | Excess foreground px | Prompted IoU / BF | Unprompted IoU / BF |
| --- | ---: | ---: | ---: | ---: |
| Historical explicit | 1,003,140 | 551 | 0.513 / 0.558 | 0.545 / 0.600 |
| Historical SAM alpha | 55,499 | 2,104 | 0.970 / 0.798 | 0.974 / 0.840 |
| Independent SAM 2.1 | 966,572 | 139,976 | 0.976 / 0.875 | 0.393 / 0.241 |
| Bidirectional | 42,686 | 3,643 | 0.976 / 0.877 | 0.979 / 0.908 |
| Consensus | 43,715 | 3,512 | 0.976 / 0.877 | 0.978 / 0.901 |

Historical masks are partitioned by the new SAM 2.1 anchor assignment to compare the same views. Those strata do not establish which historical masks were prompted. All scored Bear views were part of true multiview blocks.

- **Historical explicit** misses IoU, recall and boundary F on all 12 views. Its visible omission is the tray. **Historical alpha** passes all region floors but misses boundary F on all 12.
- **Independent SAM 2.1** misses IoU and recall on IDs 14, 16, 28, 39, 41, 42, 69 and 82, precision on 14, 16 and 42, and boundary F on those eight region-failure views plus IDs 1 and 18. Borrowed boxes can select paper or mat edges instead of the bear, or isolate one reflective component. Camera 14 has zero IoU and camera 16 has zero boundary F. At camera 28 the observed failure includes much of the tray.
- **Bidirectional and consensus** pass all three region floors on all 12 views. Both miss boundary F on IDs 1, 16, 18, 39 and 41. Camera 56 is the worst by IoU for both (.97182). Camera 1 has their lowest boundary F (.81975). Adding the independent vote gives slightly more missed foreground and a worse mean boundary score than propagation alone on this panel. [Manual-reference error overlays](bear-failure-overlays.jpg)

### Full fitting inventory and drift

All 86 RGB rows and method overlays were reviewed. Forward/reverse IoU has median .9983 and minimum .9860, with no `directional_drift` flags under the frozen .85 threshold. Independent versus video disagreement fires on 53 views. Same-track SfM label agreement over 1,839 adjacent track pairs is .9695 independent, .9984 bidirectional, .9989 consensus, .9989 historical explicit and .9978 historical alpha. The explicit mask's high consistency despite large omissions illustrates the difference between accuracy and consistency.

**Camera 36 (`1471.jpg`) is a shared, high-agreement structural failure.** The tray is clear in the RGB, but its reflective interior is broken into patches in the propagated mask. Consensus is identical in this view, and the frozen trimap leaves parts of the tray uncertain or assigned to background. Forward/reverse IoU is 1.0, and image/video IoU is .9900, so neither indicator flags it. The mask has 139 connected components. Its IoU with historical alpha is .689, with 39,937 pixels present only in historical alpha and 937 present only in propagation. On the remaining 85 views the lowest such IoU is .981. Historical alpha is a comparison inventory. These counts localize an RGB review issue and do not measure true errors on unannotated views. [Camera 36 RGB review](camera36-rgb-review.jpg)

## Boundary tolerance and annotation uncertainty

Both directed distances use Euclidean distances between raster edge-pixel centers. Prediction→reference measures distance from each predicted contour pixel to the nearest manual contour pixel. Reference→prediction reverses the roles. The symmetric distribution concatenates the two directions across the 12 views, weighting every edge pixel equally, and then computes its statistics. Mean F at each tolerance weights views equally. Both directional distributions are preserved exactly as counts of squared pixel distances per view. The supplemental 3.84 px score replays the frozen score for all 60 Bear method-view comparisons within numerical precision. [Tolerance curves](boundary-tolerance.pdf) · [Numerical boundary and trimap diagnostics](boundary-and-trimap.json.gz)

| Method | Boundary P / R at 3.84 px | F at 1 px | 2 px | 3.84 px | 5 px | 8 px | 10 px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical explicit | 0.687 / 0.511 | 0.272 | 0.421 | 0.586 | 0.659 | 0.690 | 0.696 |
| Historical SAM alpha | 0.827 / 0.824 | 0.353 | 0.549 | 0.826 | 0.937 | 0.985 | 0.992 |
| Independent SAM 2.1 | 0.448 / 0.546 | 0.220 | 0.339 | 0.452 | 0.495 | 0.531 | 0.545 |
| Bidirectional | 0.899 / 0.896 | 0.456 | 0.679 | 0.898 | 0.960 | 0.990 | 0.995 |
| Consensus | 0.893 / 0.893 | 0.450 | 0.668 | 0.893 | 0.958 | 0.988 | 0.994 |

| Method | Pred→ref mean / median / p95 px | Ref→pred mean / median / p95 px | Symmetric mean / median / p95 px |
| --- | ---: | ---: | ---: |
| Historical explicit | 15.06 / 2.24 / 98.52 | 68.17 / 3.61 / 268.41 | 45.68 / 3.00 / 243.95 |
| Historical SAM alpha | 2.39 / 2.00 / 5.66 | 2.35 / 2.00 / 5.66 | 2.37 / 2.00 / 5.66 |
| Independent SAM 2.1 | 111.33 / 72.12 / 394.44 | 50.67 / 3.16 / 264.37 | 97.70 / 57.57 / 376.45 |
| Bidirectional | 1.93 / 1.41 / 5.00 | 1.90 / 1.41 / 5.00 | 1.91 / 1.41 / 5.00 |
| Consensus | 2.00 / 1.41 / 5.00 | 1.93 / 1.41 / 5.00 | 1.96 / 1.41 / 5.00 |

Bidirectional gains about seven boundary-F points over historical alpha at 3.84 px and about two at 5 px. Its symmetric p95 is 5 px, and just 69 manual contour pixels are more than 10 px from its predicted boundary, versus 148 for historical alpha and 8,657 for the explicit masks. All 69 are outside the propagated silhouette. The propagated masks still have an inward tendency. The error overlays show narrow discrepancies at the rim, ears and raster truncations, plus occasional larger local edge omissions. The tolerance sweep cannot separate annotation error from prediction error at a single reflective edge. There is no duplicate manual tracing to estimate that uncertainty directly. The explicit masks and the unprompted still-image failures have structural omissions that remain visible even when tolerance is increased. The 5–10 px results are diagnostics only and leave all original gate outcomes intact.

## Synthetic references

Keep the original resolution-relative boundary metric. Bell and Donut use archived oracle silhouettes, Cat uses a benchmark-defined pretrained mesh with an independent depth-alignment check, and Sphere uses depth-derived silhouettes corroborated against RGB. Sphere's producing renderer receipt is unavailable. Donut comprises four singleton resets, so its video scores do not test cross-view propagation. Sphere includes five true multiview frames and one singleton. Exact per-view and prompted, unprompted and multiview strata are in the primary scoring artifact. [Frozen reference definitions](../../../protocols/MULTIVIEW_SEGMENTATION_GATE31_V1.md) · [Complete synthetic scores](primary-scores.json.gz)

| Scene | Method | Views | IoU | Precision | Recall | Boundary F | Passing all floors |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bell | Independent SAM 2.1 | 6 | 0.998 | 0.998 | 1.000 | 1.000 | 6/6 |
| Bell | Bidirectional | 6 | 0.999 | 0.999 | 1.000 | 1.000 | 6/6 |
| Bell | Consensus | 6 | 0.999 | 0.999 | 1.000 | 1.000 | 6/6 |
| Bell | Historical mask | 6 | 0.981 | 0.998 | 0.983 | 0.991 | 6/6 |
| Donut | Independent SAM 2.1 | 4 | 0.996 | 0.998 | 0.998 | 0.981 | 4/4 |
| Donut | Bidirectional | 4 | 0.995 | 0.998 | 0.997 | 0.980 | 4/4 |
| Donut | Consensus | 4 | 0.995 | 0.998 | 0.997 | 0.980 | 4/4 |
| Cat | Independent SAM 2.1 | 6 | 0.983 | 1.000 | 0.983 | 0.943 | 5/6 |
| Cat | Bidirectional | 6 | 0.999 | 1.000 | 0.999 | 1.000 | 6/6 |
| Cat | Consensus | 6 | 0.999 | 1.000 | 0.999 | 1.000 | 6/6 |
| Cat | Historical mask | 6 | 0.684 | 0.999 | 0.684 | 0.653 | 0/6 |
| Sphere | Independent SAM 2.1 | 6 | 0.992 | 1.000 | 0.992 | 1.000 | 6/6 |
| Sphere | Bidirectional | 6 | 0.992 | 1.000 | 0.992 | 1.000 | 6/6 |
| Sphere | Consensus | 6 | 0.992 | 1.000 | 0.992 | 1.000 | 6/6 |
| Sphere | Historical mask | 6 | 0.994 | 1.000 | 0.994 | 1.000 | 6/6 |

Cat's still-image failure on camera 73 is the main synthetic outlier among the new methods. Propagation restores near-complete support there. The synthetic panels do not certify Bear's reflective tray or boundary quality.

## Frozen trimaps

Precision is the correctness rate among pixels assigned that reliable label. Class coverage is the fraction of reference foreground or background correctly retained by its reliable label. Counts below are pooled over pixels. Error exclusion is the share of binary-label errors falling in trimap uncertainty. It is reported separately from the fraction of pixels excluded and from class coverage. Trimap settings were not tuned.

| Reference | Reliable FG precision | Reliable FG coverage | Reliable BG precision | Reliable BG coverage | False FG / false BG | Uncertain raster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bear | 99.9999% | 46.60% | 99.9693% | 93.03% | 1 / 2,083 | 17.52% |
| Bell | 100.0000% | 90.20% | 100.0000% | 92.49% | 0 / 0 | 8.08% |
| Donut | 99.8778% | 90.87% | 100.0000% | 93.24% | 17 / 0 | 7.29% |
| Cat | 100.0000% | 88.89% | 100.0000% | 92.80% | 0 / 0 | 8.18% |
| Sphere | 100.0000% | 94.53% | 100.0000% | 95.27% | 0 / 0 | 4.94% |

On Bear, uncertainty excludes 44,245 of 46,329 propagated binary errors (95.50%), 45,143 of 47,227 consensus errors (95.59%) and 1,104,464 of 1,106,548 independent errors (99.81%). It also drops more than half of manually marked foreground from reliable supervision. Across all 86 fitting photos the median uncertain raster fraction is 10.99%, with a 3.18–51.21% range. An independent-image error can turn much of a tracked foreground region into unknown, so high reliable-label precision does not establish useful foreground coverage. Camera 36 shows that agreeing models can still remove a reflective part. Keep these trimaps as diagnostics and defer a new geometry loss. [Per-view counts and excluded errors](boundary-and-trimap.json.gz)

## Proposed practical admission policy

Keep all frozen gate failures on record. For the downstream Bear recipe, review one RGB-only correction on camera 36, with the tray and rim included and the nearby mat and background excluded. Freeze that single replacement before any geometry work, re-review the image and its neighbors, and preserve the other 85 propagated masks. Assess the validation mask by the same image-only policy. No manual reference mask should become a prompt or a training mask.

If that review passes, propose a new explicit binary-supervision admission. Retain the original per-view region floors on the independent panel. Require the full fitting-inventory review to rule out whole-part omissions and substantial background contamination. Record the original boundary failures, tolerance curves and >10 px overlay cases as boundary risk evidence. Use those disagreements to distinguish local contour uncertainty from structural omissions instead of introducing another numeric boundary-F cutoff from this panel. This is a prospective decision for the separate reconstruction freeze. It does not retrospectively admit this benchmark under its frozen criteria or establish a mask-to-geometry accuracy bound.

With the localized defect resolved, prioritize the accepted Gate 22/23 binary foreground–background G/A recipe. Revisit confidence-aware supervision only if coherent representative masks cannot be obtained with limited RGB-only corrections. No SAM 3 comparison, new geometry appearance or material optimization is justified by this run.
