# Gate 37 V4 · Cat convention admission and Bear fitting targets

**PROCEED to separate review and authorization of the matched 50k geometry experiment.** Both corrected Cat witnesses passed the frozen signed-angle and axis-sign gates. The prediction batch completed and sealed all 86 Bear fitting targets. The admission applies to the fixed StableNormal full-model conversion used in this protocol. [Cat witness panels](cat-convention-witness.pdf) · [Bear target panels](bear-fitting-targets.pdf) · [Execution manifest](execution-manifest.json)

## Cat convention witness

Both submitted PNGs were byte-identical to the approved 128² RGB inputs. Camera 0 retained 1,341 distinct foreground RGB triplets and camera 58 retained 1,281. There were zero clipped highlight pixels in either linear reference. All eligible pixels had a valid prediction. Angular errors use the frozen conversion `-normal_model` in optical coordinates and the two-pixel-eroded reference silhouette. The file-only replay reproduced every frozen metric from the saved vectors.

| Camera | Scored / eligible | Median | P90 | P95 | >45° | >90° | Median gate ≤35° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 4,140 / 4,140 | 23.28° | 38.57° | 49.38° | 264 | 7 | Pass |
| 58 | 4,004 / 4,004 | 13.20° | 26.25° | 31.88° | 36 | 1 | Pass |

| Optical reference cohort | Agreement / count | Sign agreement | Gate ≥65% |
| --- | ---: | ---: | --- |
| +X | 412 / 412 | 100.00% | Pass |
| −X | 1,021 / 1,064 | 95.96% | Pass |
| +Y | 957 / 1,073 | 89.19% | Pass |
| −Y | 2,332 / 2,354 | 99.07% | Pass |
| −Z | 7,093 / 7,093 | 100.00% | Pass |

Axis cohorts pool the two views, require a reference component magnitude of at least .5, and can overlap. The manifest also records the corresponding counts for each camera individually. The corrected run recovered the negative X and Y sign agreement missing from the double-quantized V3 silhouettes. The camera 0 tail remains substantial, with 264 errors above 45° and several large residuals near the pedestal contact. These two views support the coordinate conversion with the corrected input. They do not establish the accuracy of every Bear target or the effect of normal guidance on reconstructed geometry. [Witness receipt](convention.json) · [Raw Cat 0 vectors](convention-cat-0.npz) · [Raw Cat 58 vectors](convention-cat-58.npz) · [Reference and error arrays](cat-signed-witness-maps.npz) · [Preserved V3 diagnosis](../failed-cat-witness-v3/RESULTS.md)

## Sealed Bear targets

All 86 fitting views were verified, including 76 new predictions and ten authenticated Gate 36 V2 exports. No validation or held view was predicted. The packed little-endian float32 array has shape `(86, 786432, 4)`. Its first three channels hold the model-coordinate vector and its fourth holds validity. The array is in C order, with the original height 1024 and width 768 at index `row * 768 + col`. The file-only verifier compared every packed vector and validity flag with the original export in frozen split order. All 67,633,152 pixels were numerically valid, including all 12,575,541 pixels in the admitted fitting masks. Validity measures usable finite normalized vectors, and Bear accuracy is unmeasured in this prediction-only batch. The Bear panels show model-coordinate predictions before world conversion, both on the full raster and restricted to the fitting foreground.

| Artifact | Exact identity |
| --- | --- |
| Target seal SHA-256 | `9a21f7ebce0203cdc74306a404786241312724b778effa0e59f205a444df6ae1` |
| Target manifest SHA-256 | `7073dd97490d0569af513a0ee041f56cc6b1cf69f14ae4657ec386c7edc24763` |
| Packed array SHA-256 | `907107d5c5fc5939f94ff664c228450be919178cbbe4ddb155844b1df3414315` |
| Packed array bytes | 1,082,130,560 |

The [86-view inventory](fitting-targets.json) binds each RGB identity, camera, seed, fitting mask, prediction provenance, NPZ hash, packed row and validity counts. The [target seal](target-seal.json) and [packed target manifest](targets.json) are copied byte-for-byte from the frozen output. The packed array and 76 Bear prediction arrays remain in the authenticated evidence directory at `/home/isavand/paper/evidence/bear-normal-gate37-targets-v4-72340a1bcb544d1db758d3324d804354`.

## Execution and resource use

| Item | Recorded outcome |
| --- | --- |
| Execution source | `b0c526948797ff4abc60bb99d59420325fac8beb` |
| V4 freeze SHA-256 | `aeec5099e93133f0df87d530eba33fdfe24cc6db7b14513af322400825ee5a04` |
| Authorization SHA-256 | `20188fd4d071af82d001d4a9cfeabecf356fecd76d347104f9bc9bdf77e54f6a` |
| Launch and cleanup | Frozen CPU preflight passed. Persistent tmux session `gate37-target-v4-72340a1b` and prediction worker exited 0. A100 GPU 0 returned to 1 MiB with no compute processes |
| Work | 2 Cat and 76 Bear forwards. Zero geometry or material optimizer updates, historical checkpoint reads, independent reference renders or retries |
| Timing | 107.59 s prediction-phase wall time, including model loading and export. Model load 7.41 s. Cat forwards 1.396 s and 0.880 s. Bear median 0.819 s, P90 0.823 s, range 0.809–0.881 s. Packing 6.21 s |
| Memory and output | Four CPUs. Peak PyTorch allocation 8.92 GiB and peak reservation 10.18 GiB. Peak host RSS 3.22 GiB. Frozen output inventory 1,604,692,158 bytes (1.49 GiB) under the 3 GiB cap |

The recorded wall time covers the timed prediction phase. CPU preflight and the separate file-only report audit are outside that timing receipt. [Per-call telemetry](inference-timings.jsonl) · [Resource receipt](predict-time.txt) · [Launcher receipt](launcher-exit.txt) · [Prediction receipt](exit-code.txt)

There is no remaining execution or convention blocker for using the sealed targets in the frozen matched experiment. The geometry comparison remains necessary to determine whether temporary normal supervision improves tray-wall or floor reconstruction. Geometry training requires its own authorization bound to the target seal above.
