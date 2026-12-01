# Gate 18 v3 — Continue from the verified Cat v2 reference

**FIX AND PROCEED after separate approval.** Cat v2 completed native reference generation for all 22 views, exited 0 and recorded its container absent. The subsequent file-only verifier stopped on the requested `2e-12` agreement between two FP32 reprojection summaries. No training arm, checkpoint load or held rendering started. The v1 silhouette failure, v2 native success and v2 offline stop retain their original records. [V2 reference protocol](CAT_INDEPENDENT_CONFIRMATION_GATE18_V2.md) · [File-only admission](../results/publication_gate18/reference-admission-v1/admission.json)

Camera 93's host/native reprojection summaries were `1.52588e-5` and `1.90735e-5` pixels. Camera 11 also differed, at `3.81470e-5` and `3.05176e-5` pixels. All other geometry fields replayed to their original precision. These differences are consistent with FP32 projection roundoff. The corrected verifier compares only that summary within one FP32 coordinate ULP at the 128-pixel raster extent (`1.52588e-5` pixels). It independently projects the original saved positions with the saved camera matrices in FP64. Native FP32, host FP32 and independent FP64 must each meet the unchanged `2e-4` scientific reprojection limit. The maximum FP64 error over all cameras was `2.25964e-5` pixels. Other geometry and component comparisons retain the original `2e-12` replay precision.

## Verified reference

The full file-only replay checked all 89 hash-bound numeric outputs, both masks, primary support, all material labels, component sums, grid decisions and work accounting. Native depth-witness silhouette IoU was .9920–.9977. Component convergence passed its unchanged `.003` absolute and `.002` relative limits without refinement. The greatest component error was `.0010664` absolute and `.0013858` relative. The v2 reference used 31,103,713,280 shadow, environment and BRDF point-directions each. The admitted reference contains 68,215 fitting, 4,861 validation and 21,845 held observations. No source camera payload was decoded and no rendering was launched during this replay. [Per-camera reprojection evidence and reference identity](../results/publication_gate18/reference-admission-v1/admission.json)

## Remaining work

Mount the v2 reference and v1 failure read-only. Bind the original acquisition, reference receipt and observation and target hashes to the v3 authorization. Train the exact original Final-Chart, Final-Ambient and K1 recipes at their fixed 10,000-update endpoints, with the original initialization checks, 5,120,000 exposures per arm, seed, fitting tape, objectives, native compatibility and lighting audit. Retain the 15 scheduled fresh checkpoint roundtrips. Then evaluate independent held L1 and unseen illumination on the original 21,845 observations and run the file-only verifiers and analysis. The continuation permits zero new reference generation, primary rays, camera decodes or historical checkpoint loads.

| Remaining phase | Frozen ceiling |
| --- | --- |
| Final-Chart and Final-Ambient, each | 10,000 updates, 19,346 shader calls, 14,863,908,864 shadow slots and existing diagnostics |
| K1 | 10,000 updates, 19,344 shader calls, 14,863,835,136 shadow slots and existing diagnostics |
| Independent held, both lights | 15,658,516,480 each of shadow and environment directions and 54,804,807,680 BRDF point-directions |

Keep the v2 image, A100 GPU 0, 4 CPU threads, 64 GiB RAM without swap, 128 PIDs, 25% CUDA allocator fraction, non-root and networkless execution and existing storage limits. Keep the 9,000 s arm and 7,200 s held watchdogs, 600 s per verifier and 2,400 s file-only analysis. The outer remaining-work limit is 39,600 s with 30 s grace. A mandatory gate stops the launch without retry. The new source, freeze and fresh path require separate approval. [V3 freeze](CAT_INDEPENDENT_CONFIRMATION_GATE18_V3.freeze.json) · [Continuation launcher](../../experiments/run_cat_confirmation_gate18_v3.sh)
