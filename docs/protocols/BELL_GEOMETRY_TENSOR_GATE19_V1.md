# Gate 19 — Geometry × anisotropic representation on Bell

**PROCEED to exact execution approval.** Reuse the two verified Gate 16 Oracle histories. Train Final-Chart-O1 and Final-Ambient-O1 only. O1 is the authenticated Bell geometry derivative assisted by perfect synthetic masks and reconstructed under the original broad-light acquisition. The material histories here use the later directional L1 acquisition. The comparison isolates the geometry input under controlled acquisition. A same-acquisition end-to-end result would require a separate experiment. [O1 handoff](../results/publication_gate12/O1-controlled-handoff.json) · [Oracle histories](../results/publication_gate16/complete-v2/RESULTS.md) · [Gate 19 inventory](../results/publication_gate19/preparation-v1/inventory.json)

## Matched acquisition

Reuse Gate 13 same-ray correspondences, with displacement at most .02, signed normals within 30°, and positive-facing support on both geometries. The 122 fitting views supply 483,062 observations. Camera 58 contributes 4,091 validation observations and the five original held cameras contribute 19,516, for 506,669 in total. The archived Gate 16 histories and the new O1 arms share bit-identical ordered pixel IDs, outgoing rays and Gate 15 Oracle L1 target RGB. Keep the 5,120,000 fitting exposures per arm and exact photometric indices, base state, normal-dependent physical initialization rule, tensor renderer, proposals, priors, objective, optimizer, seed and fixed 10,000 updates. The saved-index, ordinary sampling and Gaussian ledgers must match the corresponding Oracle arm. Verify initial Q, scalar material and RGB parity within the O1 pair. Across geometries the initialization is the same rule applied to actual native positions and normals. The O1 tracer uses only the authenticated O1 mesh. Fit inputs contain O1 positions and normals, camera outgoing rays and archived Oracle observation RGB.

Use the accepted native 32-draw compatibility gate with a diagnostic-only randomized diffuse azimuth on the same 24 camera-58 pixels. Preserve the Gate 18 seed schedules, separate RNG fork and fixed radial strata, the original .001 absolute and .02 relative tolerances, grid proxy, stochastic precision and evaluation RNG restoration. Each arm must still pass its own admission. Gate 16 Oracle receipts retain their original fixed-diffuse admission. This audit-only difference leaves training samples and evaluation definitions unchanged. No oracle material values enter optimization.

## Independent render scope

| Phase | New integration roles and support | Reuse |
| --- | --- | --- |
| Reference | True analytic receiving-surface material on O1, L1, 24 native-admission pixels | Gate 15 Oracle RGB for all fitting and evaluation targets |
| Held L1 | Chart-O1 and Ambient-O1, 19,516 common observations | True Oracle from Gate 15, true O1 from Gate 14, and both recovered Oracle roles from Gate 16 |
| Held reserved third light | True receiving-surface O1, Chart-O1 and Ambient-O1, 19,516 common observations | True Oracle, Chart-Oracle and Ambient-Oracle from Gate 16 |

The third light remains the +90° Y rotation of the original broad Bell environment. All integrations use the accepted independent FP64 Kurt/Beckmann kernel, corrected visibility, zero indirect and fixed linear exposure. Share newly traced O1 directions across roles in each grid capture and check O1 baseline visibility counts against the Gate 12 archive. The saved true-O1 L1 role uses the exact Gate 14 light and support. Its recomputed analytic widths agree at binary64 rounding scale, and base color and metallic agree exactly. Render differences use each role's accepted coarse/fine grid pair, with explicitly reported residual changes between grids. The grid-pair comparison remains meaningful when roles were refined at different pixels in their original runs.

Keep the absolute .003 and pooled-relative .002 component convergence limits. Use 256² and 512² baseline midpoint grids, with the existing absolute-first, pooled-relative-second selection and 1024²/2048² paired refinement. The probe can refine at most its 24 pixels. The held phase caps refinement at 32 rows per view and 128 per light. A failed mandatory gate stops the batch and retains completed and partial artifacts.

## Analysis

At every original 2k cadence and fixed endpoint, report receiving-surface and transported-source Q, sorted widths and signed biases, gaps, eligibility and common-eligible orientation, scalar errors and native RGB. Compare geometry effects within each representation, matched representation effects within each geometry and the descriptive difference of those differences. For independent evaluation report total, diffuse and specular errors, residual cross terms, and their grid-change estimates. Keep fixed-true geometry discrepancy, learned-versus-true error within each geometry, and learned O1 versus true Oracle as separate contrasts. The fixed-material discrepancy is a controlled physical comparison with an analytic receiving field. An optimized field can obtain a smaller image residual through material compensation.

Retain the Gate 13/14 geometric and visibility cohorts and Gate 16 fitting-coverage rules. Use Gate 12 same-world-direction visibility XOR for the incident-disagreement association. Report counts per view and pooled, missing and excess foreground, undefined foreground for each geometry, and only the jointly defined cross-geometry raster denominator. Undefined hits contribute no fabricated predictions. Treat spatial and photometric associations as descriptive. Retain the broad-light K1 pair as supporting evidence with its different acquisition labeled.

## Execution envelope

Use one fresh output and one separate authorization for the order `reference → Final-Chart-O1 → Final-Ambient-O1 → held → analysis`. Exact source, freeze, image and output identities are required. Run `experiments/run_bell_geometry_tensor_gate19.sh` on the reviewed corrected image and A100 GPU 0 with four CPUs, 64 GiB RAM without swap, 128 PIDs and 25% CUDA allocator fraction. Keep read-only source and inputs, non-root, networkless operation and stop at the first mandatory failure. Admit only ten fresh owned checkpoint roundtrips at the existing 2k boundaries. There are zero historical checkpoint loads, new primary rays, Oracle optimizer updates or replacement fitting targets.

| Phase | Work ceiling | Outer / inner time | Output |
| --- | --- | --- | --- |
| O1 probe | 133,693,440 shadow, environment and BRDF directions each | 600 / 540 s | 16 MiB |
| Two O1 trainers, each | 10,000 updates, 60,962 shader calls, 45,221,265,408 shadow slots, 30 component sweeps and two tensor predictor probes and derivative sweeps | 9,000 / 8,940 s | 8 GiB |
| O1 held pair of lights | 14,132,183,040 shadow and environment directions, 35,330,457,600 BRDF point-directions | 5,400 / 5,340 s | 512 MiB |

The whole foreground watchdog is 28,800 s with 30 s grace. Each offline phase verifier has 600 s and final analysis has 2,400 s. Total output is capped at 17 GiB. Runtime uses accepted Gate 16 and Gate 14 measurements for planning. Gate 19 native execution remains untested. No retries, tuning, extensions or automatic downstream experiments are authorized.

After Gate 19, prioritize a matched known-versus-learned Ambient comparison with the strongest compatible D2 recipe as a learned-light reference. Retain anisotropy-aware geometry, same-acquisition reconstruction, published external comparisons and real-object evaluation as publication work. Segmentation remains supporting work. [Execution freeze](BELL_GEOMETRY_TENSOR_GATE19_V1.freeze.json)
