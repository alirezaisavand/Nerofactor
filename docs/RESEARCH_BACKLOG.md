# Geometry research backlog

Updated 2026-11-27. Current Bell geometry admission and G→A handoff remain blocked
by the accepted Gate 10.2 silhouette criteria. This backlog integrates the
researcher's imperfect-segmentation clarification; it authorizes no native
evaluation, new geometry optimization or segmentation generation.

| Priority | Work item | State and completion condition |
| --- | --- | --- |
| 1 | Preserve original scientific rationale | Integrated: foreground-only mask, curvature and opacity losses intentionally mitigate anisotropic geometry degeneration under approximate geometry-stage reflectance. SAM2-unlabeled pixels are unknown. |
| 2 | Exact Bell v3 mask provenance | Complete file-only audit: 128/128 generated masks equal oracle primary-ray hits; 123 staged masks match producing freeze; 122 fitting, one validation, no held views staged. These are synthetic reference masks, not SAM2 masks. |
| 3 | Historical SAM2 confidence recovery | Scoped inspection complete: active script, prompt/threshold/propagation/export and predictor postprocessing recorded. Original score maps not recovered; binary PNGs cannot recover them. Exact per-scene producing recipes and any external archives remain unresolved. |
| 4 | Gate 10.3 checkpoint evolution and opacity | Continue existing preparation unchanged: 15k/30k/50k/300k, fixed 300k endpoint, existing mesh/volume panels and limits. Native execution remains pending its separate exact authorization. Do not repeat accepted Gate 10.2 or the original 300k optimization. |
| 5 | Select the first realistic background mechanism | Pending Gate 10.3 evidence. Stable high background opacity motivates trimap opacity; low opacity with erroneous mesh support motivates direct free-space SDF. Sampling flips, domain effects and generalization remain separate explanations. |
| 6 | Imperfect-mask acquisition and trimap design | Prepared conceptually. Future recipe must preserve original foreground, acquire scores/prompts reproducibly, admit conservative background with dual thresholds/margins/consensus and abstain on uncertainty. No GT or held-view tuning. |
| 7 | Multi-view confidence-aware free-space SDF | Prepared conceptually. Fitting cameras only, corroborated background, soft outside-positive constraint, supported domain, conflict abstention and separately frozen query/weight budget. No hard visual-hull carving. |
| 8 | Cost-effective matched optimization comparison | Future only: reuse O0; first compare same imperfect masks under R0 and one of R1/R2. Optional O1 perfect-mask binary diagnostic isolates objective under accurate masks. Other mechanism and extra seeds require a separate frozen follow-up. |
| 9 | Independent confirmation and other mechanisms | Freeze chosen method before a new dense scene or reserved acquisition. Keep directional anisotropic appearance/ambient tensors, background-NeRF interactions and geometry–material refinement as separate future studies. |

Candidate order is **existing foreground-only baseline → perfect-mask binary
diagnostic control → imperfect-mask confidence-aware trimap → multi-view
confidence-aware free-space SDF**. This is a hierarchy of controls and candidates,
not a claim that a binary background loss is the preferred realistic method.

The [Gate 10.3 preparation](results/publication_gate103/PREPARATION.md),
[scientific clarification and comparison matrix](results/publication_gate103/MASK_SUPERVISION_CLARIFICATION_V1.md),
[mask audit](results/publication_gate103/mask-provenance-v1.json) and
[SAM2 search scope](results/publication_gate103/sam2-artifact-search-v1.json)
contain the evidence and prospective definitions. Completed extraction,
checkpoint authentication, loss trajectories and Gate 10.2 analysis are reused.

## Bear geometry priorities after Gate 38 depth readiness

1. **Acquire independently checked tray depth before training.** Gate 38 found only one screened floor anchor, six wall anchors and zero rim anchors in the fitting panel, with no attributable dense depth stack. Prioritize one bounded stereo pilot using disjoint fitting source groups and the inherited calibration. Require cross-group consistency and coverage before freezing a single matched depth arm against verified G0. Keep the scan for held scoring. [Depth readiness](results/publication_gate38/depth-readiness-v1/RESULTS.md) · [Exact stereo proposal](protocols/BEAR_FITTING_STEREO_GATE38_V1.md)
2. **Retain the guided run as a verified mixed ablation.** The admitted Cat convention and 86 prediction exports establish target provenance. On Bear the guidance acts jointly on orientation and foreground opacity. Its 50k depth-tail and loose surface F-score gains coexist with increased missing silhouette support, nearly unchanged inner-wall normal medians, and absent floor ridges. Retain G0 as the control. An orientation-only gradient-path control is a conditional mechanism study if a later depth-aware intervention merits it. [Target evidence](results/publication_gate37/complete-targets-v4/RESULTS.md) · [Matched 50k results](results/publication_gate37/complete-geometry-v4/RESULTS.md)
3. **Preserve prior feasibility results and reserve independent confirmation.** Gate 36 recorded useful complementary wall orientation and 69.61° cross-view P95, with stronger A/D body and pooled-floor accuracy. Preserve the Bell same-pixel illumination variation and descriptive material associations. Keep curvature, mask confidence and anisotropic appearance as separate conditional interventions, and reserve Smoothcylinder or another authenticated anisotropic object for confirmation of a selected recipe. [Gate 36 results](results/publication_gate36/complete-v2/RESULTS.md)

4. **Keep appearance and normal reliability separate from the depth test.** Retain reliability-aware normal supervision and an orientation-only ablation as research opportunities. Preserve physical anisotropic split-sum rendering as a separate appearance-model direction with its own gradient and cost checks. [Gate 37 matched screen](results/publication_gate37/complete-geometry-v4/RESULTS.md) · [Support-aware SPD status](results/publication_gate281/preparation-v1/RESULTS.md)

## Mask-free anisotropic geometry · recovered Sphere

1. Frozen V2 is the selected approximate encoding. Its executable native adapter passes the pinned-image CPU tests. The own-mass width/gain probe supports native transfer testing. Preserve all physical-approximation failures and the unopened final cells. [Native preparation](results/anisotropic_geometry/native-pilot-preparation/RESULTS.md)
2. The fused V2 pilot completed both 50k arms and classified T-A as promising. Its normalized symmetric surface error fell 20.8% with lower common-support normal and depth errors. The prepared continuation gates both verified endpoints on independent successor replays. At 150k and 300k it tests whether the early gain persists and whether T-A changes the historical localized defect. Preserve per-arm native RNG streams, audit the second permutation and treat surface tensor outputs as latent appearance diagnostics. Keep the original failed execution and physical-accuracy qualification intact. [Verified native pilot](results/anisotropic_geometry/native-pilot-v2-complete/RESULTS.md) · [Conditional continuation](protocols/SPHERE_V2_NATIVE_CONTINUATION_V1.md)
3. Defer publication-level matched replication until the method shows useful improvement. Keep the original 300k baseline, localized and whole-surface analyses and Smoothcylinder as independent confirmation. Keep the analytic correction as an efficiency fallback.

Keep Gate 22/23 practical, Gate 37 G0 as the Bear control, and the separate Bear orientation-only, reliability and depth opportunities. No new run is authorized here.

**Sphere baseline launch status.** The paired acquisition is admitted. Repair the V1 host staging stdout contract and test the actual CLI and shell parser before requesting a fresh execution. Keep the same N-I/N-A scientific comparison and defer harmonic-moment teacher fitting until the baseline criterion can be measured. [V1 failure evidence](results/anisotropic_geometry/baseline-v1-startup-failure/RESULTS.md)

**Sphere baseline V2.** Both 300k histories and all 12 meshes are preserved. The archived labels are reversed relative to the raw Blender materials. The last CPU verifier hit a 32.74 GiB paired JSON before reaching geometry scoring. Complete one bounded CPU-only analysis using the authenticated labels and original geometry decision rule before deciding whether to fit the harmonic-moment teacher. [Native evidence and offline blocker](results/anisotropic_geometry/baseline-v2-native-complete/RESULTS.md)

**Sphere baseline V2 scoring complete.** The global screen is inconclusive. The actual anisotropic arm has 60.8% higher symmetric error at 300k, with a .00017830 gap below the .00143135 frozen threshold. A lower-hemisphere dent emerges by 150k, deepens at 300k and affects an estimated 1.25% of the reconstructed surface. All affected 300k samples map to fitting-visible reference triangles. Preserve the planned 144-feature architecture as a conditional opportunity. A prospective local metric and independent matched replication would test the spatial failure before teacher fitting. [Verified scoring](results/anisotropic_geometry/baseline-v2-scoring-complete/RESULTS.md)

**Sphere seed 6034 stopped.** The owned launch ended during the isotropic run with a 203k periodic save and no anisotropic updates. The prospective global and local tests remain available for future replication. The original seed-6033 result remains inconclusive under its frozen global rule. Advance one bounded method fit using the localized seed-6033 finding as preliminary motivation. [Partial execution record](results/anisotropic_geometry/replication-6034-interrupted/RESULTS.md)

**Sphere V2 continuation reached 300k.** Prioritize one authorized CPU recovery of saved geometry and tensor fields before independent confirmation. Report exact sampling pairing through 150k and divergence after the native shuffle at 202,753 when interpreting the 300k result. Keep the early promising decision and the historical global inconclusive result intact. [Native continuation evidence](results/anisotropic_geometry/native-continuation-v1-native-complete/RESULTS.md) · [Scoring recovery](protocols/SPHERE_V2_NATIVE_CONTINUATION_CPU_SCORING_V1.md)

**Sphere 300k and transfer priorities**

1. **Prioritize Stage-II material recovery.** Use the accepted downstream recipe on authenticated geometries and separate material, light and geometry effects through held component metrics, controlled substitutions and independent relighting where references allow. Test quantitative diffuse–specular disentanglement, effective roughness consistency under explicit scalar conventions and material–illumination ambiguity. Treat Stage-I tensor widths as latent parameters.
2. **Smoothcylinder independent transfer.** Compare only original scalar NeRO N-A and T-A on existing RGB, with authenticated existing depth maps kept for evaluation. Reuse calibrated geometry scoring and sidewall, cap and rim coverage checks. Add a scalar ablation only when it tests a specific mechanism or addresses an identified confound.
3. **Keep the Sphere evidence bounded.** The 300k result is promising, the 150k symmetric-distance comparison favored I-A, and both V2 arms avoided the sampled historical defect. Preserve per-arm native sampling and the observed reshuffle divergence. The CPU scorer completed geometry, and the later reporter failed before the camera-5 tensor–residual association. Keep that association pending and avoid a new diagnostic batch unless it changes the next decision. [Sphere 300k report](results/anisotropic_geometry/native-continuation-v1-scoring-complete/RESULTS.md)
