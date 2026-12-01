# Gate 18 v2 — Cat silhouette witness correction

**FIX AND PROCEED after separate approval.** The v1 run decoded and saved the 22 primitive calibration pairs and traced camera 0. It stopped at the silhouette gate and recorded exit code 1 and container absence. The original batch, source, freeze, authorization, traceback and numeric artifacts remain intact. No reference shadow rays, training updates or checkpoint loads occurred. [Original protocol](CAT_INDEPENDENT_CONFIRMATION_GATE18_V1.md) · [Failure and replay evidence](../results/publication_gate18/reference-failure-v1/depth-witness.json)

| Camera 0 witness | Mesh hits | Witness foreground | Intersection | Mesh only | Witness only | IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical `masks_train` PNG | 5,033 | 3,530 | 3,530 | 1,503 | 0 | .701371 |
| Archived depth foreground | 5,033 | 5,041 | 5,027 | 6 | 14 | .996037 |

Camera reprojection error was `3.05e-5` pixels, independent ray error was `1.22e-7`, and all 5,033 mesh hits were front-facing. The training PNG mask was a strict subset of the saved mesh silhouette. The existing `GlossySyntheticDatabase.get_depth` rule defines foreground as `float32(depth_code)/65535*15 < 14.5`. Replaying that rule at the existing 128×128 sample centers passes the original .90 silhouette gate on the saved Cat rays. The archive does not establish the original process that produced the training PNG mask. [Depth and mask implementation](../../scientific_sources/material_a/dataset/database.py:275)

## Bounded correction

Use the archived depth foreground as the independent alignment witness for all 22 frozen Cat cameras. Keep the historical training mask and its disagreement counts as separate diagnostics. Preserve the original .90 IoU limit, reprojection, positive-facing, normal and CPU ray-witness checks. The oracle closest-hit silhouette continues to define reference, fitting and scoring support. Depth and training masks do not select or remove individual samples. The 21 remaining camera gates have yet to run.

Mount the original failed batch read-only and reuse its exact numeric calibration arrays and camera 0 rays. Record both masks beside each raster and verify that the reused ray arrays are identical. Run the already planned CPU witness checks for all cameras, including camera 0, during the approved reference phase. Perform 344,064 new primary rays for the 21 unstarted cameras and account for 16,384 reused rays. Decode zero new camera payloads. The source images, camera identities, mesh derivation, camera split, material field, illumination, renderer, integration tolerances, refinement, optimizer, seeds and fixed 10k endpoints follow v1.

| Phase | Updated work ceiling |
| --- | --- |
| Geometry | 344,064 new primary rays, 16,384 reused rays, 176 independent CPU ray checks, zero camera decodes |
| L1 reference | At most 105,716 foreground rows by the depth-witness gate, 38,332,006,400 each of shadow, environment and BRDF point-directions |
| Final-Chart and Final-Ambient, each | 10,000 updates, 20,354 shader calls, 15,659,802,624 shadow slots, existing diagnostics |
| K1 | 10,000 updates, 20,352 shader calls, 15,659,728,896 shadow slots, existing diagnostics |
| Independent held L1 and unseen combined | 17,277,911,040 shadow directions, the same number of environment directions, and 60,472,688,640 BRDF point-directions |

Keep the original phase and outer watchdogs, including the 51,000-second foreground cap and 30-second grace, the same corrected image, A100 GPU 0 and original memory, output and isolation limits. The batch conditionally trains only after the reference geometry and numerical checks pass, with 15 fresh owned checkpoint roundtrips across the three arms. Stop on any mandatory failure and preserve the new evidence. Actual convergence and runtime remain untested. The v1 authorization was consumed by the stopped launch. Separate approval must bind the v2 commit, freeze, fresh path and revised work ceilings before any new ray query, integration or training. [v2 freeze](CAT_INDEPENDENT_CONFIRMATION_GATE18_V2.freeze.json) · [v2 launcher](../../experiments/run_cat_confirmation_gate18_v2.sh)
