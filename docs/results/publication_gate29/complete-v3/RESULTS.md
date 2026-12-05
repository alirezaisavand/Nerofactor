# Gate 29 V3 · Official NeRO Stage I on Bell L1

**The official NeRO geometry baseline completed and passed file-only verification. Keep Gate 22/23 as the practical pipeline.** On the fixed 300k endpoint, NeRO has lower typical normal error than Gate 22 on shared held foreground, but far more excess silhouette support and slightly higher fixed-material RGB error. Against RGB-only Gate 25-A, NeRO has higher normal and displacement tails and higher fixed-material RGB error on the same pixels. The next priority is a separately approved official NeRO Stage II comparison on Bell L1. [Endpoint overview](endpoint.pdf) · [Primary matched-support comparisons](primary-pairs.pdf)

## Evaluation and full-raster support

All methods use one seed on the same Bell L1 development acquisition with 122 fitting, one validation and five held views. Measured geometry uses the common domain-aware extraction. Gate 22 and Gate 24 use image-derived masks. NeRO and the two Gate 25 histories learn from full-frame RGB without explicit silhouette loss. NeRO versus Gate 22 compares complete recipes. NeRO versus 25-A keeps the absence of masks in common while their appearance, losses, training schedules and initial model states differ. These paired observations do not isolate an appearance effect or establish cross-object robustness. [Frozen protocol](../../../protocols/BELL_OFFICIAL_NERO_STAGE1_GATE29_V3.md) · [Gate 25 factorial evidence](../../publication_gate25/complete-v1/RESULTS.md)

| Method | Fitting IoU | Held IoU | Held precision / recall | Held missing / excess / invalid common | Held valid |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official NeRO | 94.750% | 94.744% | 94.821% / 99.914% | 17 / 1,083 / 78 | 19,751 |
| Gate 22 | 99.820% | 99.819% | 99.929% / 99.889% | 22 / 14 / 85 | 19,739 |
| 25-A | 94.918% | 94.953% | 95.026% / 99.919% | 16 / 1,038 / 51 | 19,779 |
| Gate 24 | 99.806% | 99.784% | 99.824% / 99.960% | 8 / 35 / 111 | 19,727 |
| 25-B | 95.359% | 95.339% | 95.371% / 99.965% | 7 / 963 / 54 | 19,785 |

The table counts every held raster pixel, with 81,920 pixels and 19,846 oracle foreground hits. Excess NeRO support extends into the fitting split, with 26,698 excess hits versus 231 for Gate 22 and 25,869 for 25-A. Validation camera 58 has 94.926% IoU, two missing hits, 220 excess hits and 14 invalid common observations. Fitting, validation and held per-camera records include invalidity causes and available domain exclusions. [Silhouette maps](held-silhouette.pdf) · [Per-camera table](per-camera.csv.gz)

## Held geometry and independent fixed-material rendering

Each geometry is scored against the oracle with true materials, fixed L1 radiometry and its own incident visibility. Geometry distributions use the shared foreground surface hits, including invalid correspondences. Rendering uses the stricter shared valid support. These renders measure the effect of geometry on a fixed-material image. Material and illumination recovery require a separate experiment.

| Held scope | Geometry hits / valid render | Normal p99 °, NeRO / comparator | Displacement p99 × 10³, NeRO / comparator | Diffuse / specular / total linear RMSE × 10³, NeRO | Same components, comparator |
| --- | ---: | ---: | ---: | ---: | ---: |
| NeRO + Gate 22 | 19,818 / 19,701 | 14.904 / 16.667 | 7.594 / 7.945 | .859 / 1.725 / 2.090 | .671 / 1.872 / 2.025 |
| NeRO + 25-A | 19,828 / 19,740 | 15.272 / 13.573 | 7.627 / 4.741 | .883 / 1.733 / 2.112 | .730 / 1.683 / 1.948 |
| NeRO + Gate 24 | 19,824 / 19,675 | 15.055 / 17.960 | 7.628 / 8.879 | .826 / 1.705 / 2.051 | .678 / 1.916 / 2.078 |
| NeRO + 25-B | 19,829 / 19,734 | 15.271 / 13.333 | 7.645 / 4.339 | .867 / 1.716 / 2.083 | .581 / 1.598 / 1.761 |

On the Gate 22 pairing, typical normal error is .837° versus 1.196°. NeRO has 53 normals above 30° and 28 displacements above .02, compared with 66 and 41 for Gate 22. Median displacement increases from .001069 to .001237. NeRO's better specular RMSE comes with worse diffuse RMSE and a 3.2% increase in total RMSE. On the 25-A pairing, NeRO has 58 versus 44 severe normal errors and 30 versus 12 severe displacements. Total RMSE rises 8.4%. On the 25-B pairing it rises 18.3%. The small total RMSE difference versus Gate 24 is close in magnitude to the coarse–fine residual changes. [Normal-error maps](held-normal_degrees.pdf) · [Displacement maps](held-displacement.pdf)

The all-method intersection has 19,815 geometry hits and 19,651 valid render observations. Every held camera contributes at least 98.97% of its oracle foreground to the valid intersection. The NeRO normal median/p95/p99 is .837°/4.629°/14.871°, and absolute displacement median/p95/p99 is .001237/.004140/.007587. The total RGB RMSE for NeRO, Gate 22, 25-A, Gate 24 and 25-B is respectively .002034, .001983, .001884, .002056 and .001736. On each method’s own support those RMSEs are .002123, .002051, .002066, .002142 and .001816. The verified archive records all depth and normal tails, relative L2, component errors, and own and paired support. [Full numeric comparison](comparison.json.gz)

On the matched six-camera incident panel, NeRO disagrees with oracle visibility on 339 of 24,074 directions above both methods and the oracle, versus 90 for Gate 22. Against 25-A the counts are 342 versus 278 on 24,075 directions. The five-method intersection has 378 points and 23,728 jointly above directions, with visibility disagreements of 309, 66, 248, 73 and 165 in the table order. Horizon disagreement counts are 380, 499, 364, 568 and 344. These counts accompany the rendering differences and do not isolate the effects of visibility from positions and local frames. All component convergence checks pass without high-resolution refinement. The largest coarse–fine absolute change is .001276 and the maximum component relative L2 is .000914, within .003 and .002 respectively. NeRO's pooled RGB coarse–fine residual RMSE is about .0000244.

## Extraction and native verification

The single 512³ field produced both meshes. The official sentinel extraction has 1,041,732 faces, ten zero-area faces and 35.5% of its surface area near the unit sphere. The common policy retains 691,442 nondegenerate faces after ten exact-zero removals. It has one connected component, 1,734 open boundary edges and zero nonmanifold edges. The raw field has 4,043,070 negative nodes outside the supported sphere. Boundary-induced crossings in the sentinel field are visible in the diagnostic slices. The original export is retained as published-method evidence, with geometry tables using the common mesh. All 512 common-policy SDF witnesses are eligible, with zero interior and signed orientation failures. The geometry is eligible under the frozen checks and has no downstream admission. [Extraction sections](extraction-sections.pdf) · [Native evaluation receipt](evaluation.json.gz)

The worker verified all 19 cache files and the accepted plugin, with zero maximum FG texture error. The original independent CPU witness had maximum origin and direction errors of 5.96e-8 and 7.61e-8. The complete CUDA camera check and its frozen TF32 limits are listed below. The two first Adam returns preserved zero-LR immobility and then produced parameter movement. The 1k checkpoint roundtripped weights and optimizer before training continued. The final LR was 2.5e-5. The 60th validation at 300k measured 33.53 dB on camera 58.

| Native camera quantity | Actual maximum absolute difference | Frozen limit |
| --- | ---: | ---: |
| Origin | .000730753 | .003 |
| Direction | 0 | .002 |
| Near | .000897408 | .012 |
| Far | .000897408 | .012 |
| Human-coordinate pose | .002216578 | .009 |

Training took 7 h 17 min 35 s and evaluation took 5 min 38 s. Training charged 153.6M rays and 24.576B sample slots, plus 61,440 validation rays and 9,830,400 validation slots. The endpoint used 384 independent CPU ray witnesses, 97,536 incident-ray slots, and 6,472,007,680 BRDF point-directions and shadow directions each. Peak training CUDA allocation and host RSS were 6.05 and 9.61 GiB. The host recorded all four exit codes as zero and both native containers as absent. The frozen verifier recorded zero roundoff events. The batch used two fresh owned CPU checkpoint deserializations, with zero historical loads, retries or material updates. [Training receipt](training.json) · [Verification](verification.json) · [Execution and mesh manifest](execution-manifest.json)

## Publication decision

Prepare one official NeRO Stage II run on Bell L1 with a prospectively chosen compatible extraction policy and matched acquisition and reporting against Gate 22/23. Keep official-export interoperability separate from the common-policy geometry comparison, especially given the recorded zero-area faces and artificial closure. Preserve the known-geometry Stage II evidence as a separate control. The geometry results support keeping Stage I as the external baseline and Gate 22/23 as the practical pipeline. They leave learned-material recovery, held relighting and real-object robustness open. Keep the four Gate 25 controls, Gate 27 C as the leading future appearance candidate, and integrated SPD geometry blocked.
