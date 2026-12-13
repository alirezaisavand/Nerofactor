# Geometry research opportunities

## Gate 24 and Gate 25 update · 2026-12-03

Gate 22 geometry and Gate 23 Final-Ambient-Joint remain the practical baseline. Gate 24 reduced median displacement and missed foreground while increasing normal-error tails, excess hits and independent specular error. Gate 25 isolates whether the degree-two tensor intervention behaves differently without explicit silhouettes. [Gate 24 results](results/publication_gate24/complete-v1/RESULTS.md) · [Gate 25 protocol](protocols/BELL_MASK_TENSOR_GATE25_V1.md)

## Gate 25 results · 2026-12-05

The tensor correction improves matched fixed-material rendering without explicit masks on Bell L1, but only partly recovers the lost silhouette support. Keep Gate 22/23 as the practical pipeline and defer RGB-only downstream material optimization. Prioritize independent realistic-object validation and a compatible external comparison. Retain native and foreground-normalized depth and normals, foreground opacity, signed mesh-intersection normals and an explicit opacity/mesh disagreement map in future diagnostic designs, including high-opacity mesh misses. Gate 25 added no native volumetric queries. [Four-cell results](results/publication_gate25/complete-v1/RESULTS.md)

## Gate 26 findings · 2026-12-05

- Prioritize physical appearance and normal-gradient fidelity with a matched fixed-geometry neural comparison. The unoccluded deterministic quadrature is the physical control. Preserve Ambient's unified SPD tensor, higher angular integration, isolated anisotropic FG, lobe-dependent visibility and material–illumination ambiguity as separate intervention opportunities.
- Preserve Gate 25’s explicit-mask versus local surface-accuracy tradeoff and the RGB-only tensor arm’s earlier valid correspondence recovery. Keep the Gate 24 volumetric display protocol and add foreground-normalized depth/normal and opacity–mesh disagreement channels when evaluating future histories.
- Keep Sphere as a challenging mask-free stress candidate because the researcher observed weak reconstruction without mask loss. Audit existing RGB, calibration, masks and the historical mesh first. The archived material runs use a fixed mesh, and the geometry source/mask lineage remains unverified.
- Preserve independent realistic-object validation and a published-method comparison as essential requirements. The local analytic CPU evidence leaves the practical pipeline unchanged. [Gate 26 results](results/publication_gate26/complete-v1/RESULTS.md) · [Next matched comparison](results/publication_gate26/complete-v1/FIXED_GEOMETRY_FOLLOWUP.md)

## Gate 27 preparation · 2026-12-05

The smallest next appearance test is a fixed-geometry fit with original radial, Gate 24 degree-two, physical SPD-moment and directional-quadrature decoders. Preserve the L0/L1 controls and use the prospectively specified asymmetric L2 to test degree-two orientation sensitivity. Evaluate gradients after fitting and profile bounded gain/roughness only on the frozen subset. Keep the costs of deterministic integration and the role of illumination structure explicit. Defer a large FG table and anisotropic visibility. Keep Sphere as an unadmitted stress candidate, and reserve independent realistic-object validation and external comparisons as publication requirements. [Gate 27 protocol](protocols/GEOMETRY_APPEARANCE_GATE27_V1.md)

| Priority | Opportunity | Scientific goal and cost |
| --- | --- | --- |
| Essential | Independent realistic-object validation and external comparison | Establish transfer and compare with prior methods on compatible acquisitions and metrics. Freeze the selected method before evaluating a realistic object. High publication value and acquisition cost. |
| High | Physically constrained higher-order anisotropic encoding | Test whether the current degree-two correction misses directional structure relevant to geometry. Preserve principal-axis symmetries and measure geometry and fixed-material rendering on matched support. |
| High | Deterministic directional integration | Use a small fixed directional rule as a higher-fidelity controlled comparison. Measure additional calls and gradients before a full history. |
| Conditional | Anisotropic FG | Isolate integrated reflectance and masking changes after there is evidence to distinguish them from the directional encoding. |
| Conditional | Directional visibility | Resolve lobe-integrated visibility separately from FG and encoding changes, concentrating diagnostics on measured grazing and self-shadow errors. |

## Gate 27 results · 2026-12-05

Keep the Gate 22/23 practical pipeline and all Gate 25 supervision evidence. Integrated SPD moments consistently outperform both native encodings in the controlled learned-appearance comparison. Preserve them as the next feature-level candidate. The learned directional integration yields the closest radiance Jacobians with 576 directions, while L2 loss descent and gain/roughness projection expose residual limitations. Keep it as a physical control. A compact physically constrained light representation and explicit nuisance assessment would be prerequisites for another integration intervention. Defer a full geometry history and prioritize independent realistic-object validation and a compatible published-method comparison. Preserve Sphere as a mask-free stress candidate pending an asset and provenance audit. [Gate 27 results](results/publication_gate27/complete-v1/RESULTS.md)

## Gate 28 results · 2026-12-05

1. Prioritize one official NeRO geometry comparison on the admitted Bell L1 acquisition. Complete the pinned upstream Stage I configuration and extraction entry points first. Report the segmentation and objective differences relative to Gate 22.
2. Prepare an independent realistic-object comparison, starting with Bear's calibrated photographs and aligned reference mesh. Cat remains the demonstrated independent material benchmark. Sphere remains a mask-free stress candidate, with opaque RGBA alpha, missing nominal test images and unauthenticated production lineage.
3. Retain the physical SPD appearance candidate and fixture measurements. No quadrature cleared the prepared geometry derivative gates. At 768 slots the grazing Jacobian and near-normal gauge defects remain, with approximately 10.8× CPU appearance cost at 512 shaded points. Consider a continuous gauge transition and physically derived grazing angular allocation before further geometry execution. Keep the future whole-recipe Bell L1 comparison to one history unless a claim specific to integrated angular features justifies a matched radial control.
4. Preserve the Gain/roughness question for C as an identifiability opportunity. Keep Gate 22/23 practical, the four Gate 25 cells intact and Gate 27 D as a directional physical control. Defer a broader appearance factorial, native trials with unqualified rules and downstream material optimization. [Gate 28 fixture results](results/publication_gate28/preparation-v1/RESULTS.md)

## Gate 28.1 results · 2026-12-05

1. Prioritize the single official NeRO Stage I Bell L1 baseline on the authenticated 122/1/5 acquisition. Its official source, training and extraction entries, build pins and RGB-only data are inventoried. Qualify the exact native runtime and launcher before execution.
2. Use the fixed Bear 86/1/10 split for realistic validation after separate image-mask and aligned-mesh readiness. Cat remains an independent material benchmark. A dense matched geometry experiment would require 106 additional admitted fitting views. Keep Sphere as an RGB-only stress case with archived evaluation silhouettes.
3. Keep Gate 22/23 practical and Gate 27 C as the feature candidate. Gate 28.1 smooth gauge blending resolved the measured near-normal jump, but the support-warped rule worsened grazing derivatives and stopped at the stress gate. Defer the native SPD witness and further quadrature sweeps. If physical appearance work resumes, use a compact symmetry-preserving moment approximation with explicit derivative gates and shared physical masses. [Gate 28.1 results](results/publication_gate281/preparation-v1/RESULTS.md)

## Gate 29 preparation · 2026-12-05

- Execute the single approved official NeRO Stage I Bell L1 comparison before adding further geometry variants. Compare Gate 22 as a complete recipe and Gate 25-A as the RGB-only project control. Preserve the upstream sphere-closure export and use common domain-aware meshes for geometry and fixed-material scores.
- Preserve Gate 22/23 as the practical pipeline and Gate 27 C as the leading appearance candidate. Suspend direct quadrature development after the Gate 28.1 grazing-gradient failures. The next numerical direction is a compact symmetry-aware moment approximation with radiance and geometry-gradient gates.
- Freeze a realistic-object method before Bear held evaluation. Audit the conflicting fitting-mask provenance using original images and masks independently of the reference mesh. Preserve Cat’s independent material comparison and reserve new dense acquisition before claiming a Cat geometry result. Keep Sphere as a prospective RGB-only stress case. [Gate 29 readiness and publication plan](results/publication_gate29/preparation-v1/READINESS.md)

## Gate 29 execution · 2026-12-05

The one authorized NeRO launch stopped before optimization when the copied nvdiffrast build cache was rebuilt with changed binary bytes. Reuse the established metadata-preserving cache transport under a fresh exact freeze, retaining the original plugin identity and native gates. The external geometry comparison remains the publication priority. There are no NeRO scientific outcomes from this batch. [Execution and failure evidence](results/publication_gate29/execution-failure-v1/EXECUTION.md)

## Gate 29 V2 execution · 2026-12-05

V2 passed the nvdiffrast identity and FG texture gates. Official NeRO stopped on the first forward because its human-axis prefix writes to a broadcast tensor with overlapping storage for the 122 fitting poses. A CPU camera-only check reproduced the issue and matched the original per-camera results by filling the common row before broadcast. A versioned compatibility adapter and a complete-batch camera witness are the smallest proposed changes. The single approved launch ended with zero updates and no geometry outcomes. [V2 execution evidence](results/publication_gate29/execution-failure-v2/EXECUTION.md)

## Gate 29 V3 execution · 2026-12-05

Official NeRO Stage I completed and verified at 300k. It had lower typical shared-surface normal error than Gate 22, substantially more silhouette excess, and 3.2% higher pairwise fixed-material RGB RMSE. Against RGB-only 25-A its normal and displacement tails and fixed-material RGB error were higher. Keep Gate 22/23 practical and NeRO as the authenticated external geometry baseline. Next prepare a separately approved official Stage II Bell L1 comparison with an explicitly declared extraction policy. Retain all four Gate 25 controls and Gate 27 C, and keep integrated SPD reconstruction blocked. [Gate 29 V3 results](results/publication_gate29/complete-v3/RESULTS.md)

## Gate 30 preparation · 2026-12-05

- Complete the official NeRO Bell end-to-end comparison at fixed 10k and 100k from one original schedule. Preserve the official sphere closure with only ten exactly degenerate faces removed for interoperability. Keep the standalone common-extraction geometry results distinct from end-to-end evidence.
- Prioritize realistic-object confirmation on Bear after the external end-to-end comparison. Authenticate the fixed 86/1/10 acquisition, fitting-only mask provenance, mesh alignment and measurement definitions before opening held outcomes. Keep Bell as synthetic development evidence and Cat as reserved material-only confirmation.
- Study how to combine reliable silhouette support with accurate local RGB-only geometry. Preserve all four Gate 25 cells and the Gate 29 complete-recipe comparison as sources for that question. Defer further internal Bell geometry ablations.
- Use the existing component residuals, fitted-light substitutions and visibility evidence to characterize material/light compensation. Keep associations distinct from causal evidence. Consider a compact symmetry-preserving SPD angular-moment approximation with geometry-derivative checks if appearance work resumes. Gate 27 C remains the feature candidate and direct-quadrature SPD geometry remains blocked.

[Gate 30 protocol](protocols/BELL_OFFICIAL_NERO_STAGE2_GATE30_V1.md) · [Paper evidence matrix](PAPER_EVIDENCE_MATRIX_GATE30.md)

## Gate 30 execution · 2026-12-06

The official Bell Stage II 100k history and both fixed held evaluations passed verification. Keep Gate 22/23 practical and Gate 29 as the external geometry baseline. Gate 23’s unseen-third-light RGB RMSE is .00397 versus .03592 for NeRO at 100k on 19,701 common valid observations. NeRO’s native reconstruction improves from 10k to 100k while its independent relighting and metallic bias worsen. Preserve the distinction between strong native reconstruction, diffuse/specular compensation and independent material recovery. The native zero-inner control and independent direct integral also differ substantially. Future work can isolate visibility-associated compensation and estimator contributions without changing these results.

Prioritize independent Bear evaluation on the fixed 86/1/10 split, with fitting-only mask-provenance resolution and calibrated camera and mesh checks before held access. Retain the external anisotropic comparison as an open requirement. Gate 27 C remains the leading appearance candidate. Integrated SPD geometry remains blocked, with compact derivative-faithful moments a deferred direction.

[Verified end-to-end results](results/publication_gate30/complete-v1/RESULTS.md) · [Paper evidence matrix](PAPER_EVIDENCE_MATRIX_GATE30.md)


## Gate 31 preparation · 2026-12-06

- Prioritize the independent Bear practical G→A experiment, using the existing image alpha for the bear-and-tray assembly and the release-authenticated scan in its as-issued frame. Keep the real-object shot response, near-field reflectance, missing relight truth and single-scene scope explicit. Retain a matched 10k Chart control on the same successful reconstruction, and the official NeRO real-object pipeline as subsequent bounded comparisons. [Readiness](results/publication_gate31/preparation-v1/READINESS.md)
- Keep a Bell native NeRO direct-only replay with the two completed endpoint weights, known outer environments and zero inner light. This prospective control tests native versus independent estimator disagreement without repeating optimization. [Work proposal](results/publication_gate31/preparation-v1/NERO_DIRECT_FOLLOWUP.md)
- Gate 22/23 remains practical, Gate 29/30 remains the accepted official isotropic external comparison, and Gate 27 C remains the strongest future geometry-appearance candidate. Integrated SPD geometry is blocked. Retain the Gate 25 factorial and keep a published external anisotropic comparison and independently captured real-object relighting in the backlog.


## Gate 31 revision · 2026-12-06

| Priority | Opportunity | Impact, novelty, feasibility and cost |
| --- | --- | --- |
| 1 | Reusable fitting-only multiview segmentation | High practical impact and low method novelty. The available SAM 2.1 runtime keeps first-pass cost low. Stop once a binary policy passes independent review. |
| 2 | Matched Chart/Ambient on one authenticated real reconstruction | High impact for representation attribution and feasible once Bear G→A exists. Reuse the Ambient history and run one matched 10k Chart control. |
| 3 | Published external anisotropic comparison | High publication impact and complementary novelty evidence. Availability and metric compatibility dominate feasibility. Expect at least one external training schedule. |
| 4 | Known-light native NeRO direct-estimator diagnostic | High value for interpreting Gate 30 and low novelty. The two archived endpoint reads and four fixed native routes make it relatively inexpensive. |
| 5 | Sensitivity to segmentation errors | Potential high impact if the admitted binary masks show limited robustness. Reserve prospective same-acquisition geometry and material controls. Expensive because geometry training dominates. |
| 6 | Confidence-aware foreground/background opacity | A practical adaptation of established partial-label supervision. Consider it only if limited image-only corrections cannot yield reliable binary masks. Once justified, use one matched supervision experiment. |

Gate 22/23 remains the practical baseline and Gate 29/30 the accepted official external evidence. Bear's historical alpha admission is withdrawn. Keep the 300k/10k recipe provisional while segmentation, scoring-only annotations and real acquisition readiness are resolved. Gate 27 C remains the leading geometry appearance candidate and integrated SPD geometry remains blocked. [Revised Gate 31 readiness](results/publication_gate31/segmentation-v1/READINESS.md)


## Gate 31 independent annotations · 2026-12-10

The scoring-only Bear panel is complete. Historical explicit masks miss most of the tray and historical SAM alpha fails the boundary-F floor on all 12 annotated views. Binary reconstruction supervision remains blocked. Prioritize the frozen SAM 2.1 inference and evaluation before deciding whether limited RGB-only corrections or confidence-aware foreground/background deserve a new experiment. [Independent Bear results](results/publication_gate31/annotation-integration-v1/RESULTS.md)


## Gate 31 segmentation execution · 2026-12-10

Prioritize a single RGB-only correction for Bear camera 36 and a separate, explicit binary admission review. Bidirectional SAM 2.1 is the strongest supported Bear choice. Five small-contour failures remain under the original boundary-F heuristic, and the out-of-panel camera 36 tray omission is the actionable structural failure. Defer confidence-aware geometry supervision unless the focused review reveals further structural uncertainty. The frozen trimap excludes 95.50% of propagated binary errors while retaining only 46.60% of annotated foreground. Keep the Gate 22/23 G/A recipe and defer geometry appearance innovation. [Verified Gate 31 synthesis](results/publication_gate31/execution-v1/RESULTS.md)


## Gate 31 targeted readiness · 2026-12-10

The sparse RGB-only prompts and exact two-camera correction envelope are ready for approval. Camera 36 needs a fitting-mask correction and camera 49 needs a validation prediction. Retain the 85 unchanged bidirectional fitting masks and scoring-only manual panel. Prepare the executable reconstruction freeze only after both replacement masks pass visual review. Preserve the original binary region floors and report boundary uncertainty without defining a new threshold from this panel. [Targeted preparation](results/publication_gate31/targeted-preparation-v1/READINESS.md)

## Gate 31 practical binary admission · 2026-12-10

The targeted camera 36 and 49 masks passed RGB review. The admitted Bear reconstruction uses the unchanged Gate 22/23 geometry and conditional material recipe with the newly bound binary inventory. [Verified mask execution](results/publication_gate31/targeted-execution-v1/RESULTS.md)

Defer one narrow boundary-band robustness test. Erode the admitted propagated mask to define reliable foreground. Take the complement of its dilation as reliable background and ignore the intervening band in direct mask supervision. Keep the full-ray denominator and photometric supervision throughout the image. This uses a local morphological margin around the admitted mask. The earlier three-model agreement trimap retained only 46.60% of annotated foreground. Leave the current binary recipe in use for the first Bear reconstruction. [Trimap evidence](results/publication_gate31/execution-v1/RESULTS.md)

## Gate 31 Bear geometry and compatibility stop · 2026-12-10

Reuse the verified fixed-300k Bear mesh and 12,642,236 geometry-derived fitting observations. The narrow execution priority is the compatibility budget binding and a separately authorized compatibility-first continuation of the original conditional 10k recipe. Preserve zero material updates in V2 and keep segmentation closed. The scan shows a recessed tray where the reconstruction presents a flatter surface despite strong fitting-mask agreement. Treat interior reflective geometry as a limitation of the current real transfer evidence and retain anisotropy-aware geometry as a separate future experiment with a controlled contrast. Held appearance, illustrative proxy relighting and a published external anisotropic comparator remain open. [Bear geometry and failure report](results/publication_gate31/geometry-v2/RESULTS.md)

## Bear material continuation

The fixed 300k mesh preserves outer silhouette support but misses the tray recess. Keep reflective interior geometry as a separate appearance-model question. After the compatibility-first 10k Ambient continuation, use the saved optimization trajectories to judge whether a training-budget sensitivity comparison is justified. Bear's 0.405 effective passes and Bell's approximately 10.42 passes limit equal-budget interpretation. Preserve a matched Chart/Ambient comparison on real geometry, material/light recovery on the authenticated reference scan as a geometry-error diagnostic, narrow boundary-uncertainty supervision if independently justified, and real-object and external anisotropic comparisons. [Continuation protocol](protocols/BEAR_PRACTICAL_MATERIAL_GATE31_V3.md)

## Gate 31 verified Bear material transfer · 2026-12-11

The fixed 10k Final-Ambient-Joint history completed on the authenticated Bear mesh. It covered 40.5% of the fitting pool and improved shaded validation through the final interval. The held object appearance, learned-light scale changes, severe tray geometry error and uncalibrated proxy relighting bound the real-object claims. Preserve the completed geometry and material endpoints. Prioritize a matched first-1,000-update mask × SDF stability study on Bear and Sphere, subject to Sphere evaluation admission. Keep a matched real-geometry representation control and calibrated real-object relighting as separate follow-ups. [Verified Bear results](results/publication_gate31/material-continuation-v3/RESULTS.md)

## High-priority Bear geometry · mask loss × curvature loss

The researcher recalls better recessed-tray geometry in historical Bear runs with mask and curvature disabled. A labeled July archive corroborates the visible recess and also implicates a change to the separate opacity objective. Both labeled July variants display a recess, and a later mask-labeled preview displays floor ridges. The producing configs are unverified. Retain the hypothesis that direct mask loss contributes to Gate 31's tray failure and keep curvature's individual effect open. [Historical audit and figures](results/publication_gate31/historical-geometry-loss-audit/REPORT.md)

Reuse completed Gate 31 V2 as the mask-on/curvature-on cell. After the higher-priority initialization study, use mask-off/curvature-on as the first new arm in this deferred factorial. Complete mask-on/curvature-off and mask-off/curvature-off if warranted. Keep separate opacity regularization and every other geometry term, data/input policy and fixed 300k schedule. Freeze independent tray, rim/interior and bear-body evaluation alongside the existing whole-object scan metrics and full support accounting. Use the results to decide whether background-only, foreground-only, a changed mask-weight schedule or narrow boundary-uncertainty supervision warrants an isolated follow-up. Keep the current material continuation on its authenticated mesh and unchanged recipe.

## High-priority cross-object geometry supervision · 2026-12-11

Test whether one transferable supervision policy can preserve robustness on Sphere and Smoothcylinder and retain concavities and fine detail on Bear, Cat and Horse. The historical archives establish plausible failure modes and loss schedules, with producing-run identity, matched inputs and individual causal effects unresolved. On Bell, the controlled Gate 25 result shows the need to track both silhouette support and local surface quality. [Cross-object historical audit and controls](results/publication_gate31/historical-geometry-loss-audit/CROSS_OBJECT_REPORT.md) · [Bell factorial](results/publication_gate25/complete-v1/RESULTS.md)

Admit a calibrated Sphere evaluation split and reuse the fixed Bear acquisition and scan. Test early mask strength jointly with stability strength using the first-1k design below. Preserve the separate opacity penalty and keep mask-off/curvature-on as the first later Bear mask × curvature arm against Gate 31 V2. Use staged foreground/background and curvature/opacity comparisons, paired early optimization evidence and separate tray-floor, wall, rim and body outcomes. Defer adaptive fitting-only supervision and an isolated anisotropy-aware appearance comparison until those contrasts justify them. Confirm the same policy prospectively on independent data. Keep Bear material continuation on its existing recipe and geometry.

## Very high priority · first-1k mask × SDF stability · 2026-12-11

Test the mask–stability interaction before the broad mask × curvature study. Use a matched within-scene 3×2 on Bear and, after calibration and scoring admission, Sphere. Vary only the first-1k mask multiplier and the strength of the original 500/1k stability schedule. All cells use identical loss schedules from iteration 1k. Preserve paired initialization, optimizer and ray streams, the exact asymmetric stability denominators and Gate 31's original foreground/background objective on Bear. Record raw and weighted terms, shared-SDF gradient norms and cosines, constraint activity, Adam scaling, opacity and fixed early geometry snapshots. Continue informative arms to fixed 300k endpoints under prospective rules and retain independent tray subregions, body and Sphere robustness metrics. [Source audit, historical evidence and proposed study](results/publication_gate31/historical-geometry-loss-audit/INITIALIZATION_REPORT.md)

Reserve matched isotropic and anisotropic observations of the same geometry under the same lights to test appearance mismatch separately from reflectivity and geometry complexity. Keep foreground/background decomposition, curvature and opacity contributions, boundary uncertainty and anisotropy-aware appearance as complementary work. The target is a transferable initialization and supervision policy. Keep the Bear V3 material continuation on its authenticated geometry and current freeze.

Smoothcylinder (`nerf/smoothcylinder`) is the corrected historical scene and a reserved independent confirmation benchmark. Keep the distinct Cylinder archive as provenance. If the original Sphere Blender scene becomes available, verify geometry, transforms, calibration, lighting and compositor depth against the existing acquisition before admitting a reference or proposing a material-only acquisition pair.

## Gate 32 V1 stop and Bear material budget · 2026-12-11

The first Bear initialization arm stopped at a missing historical metadata import before any geometry work. Retain the zero-update record. The closed-runtime CPU regression supports the metadata-only V2 fix, which preserves the same six-arm factorial and requires fresh exact approval. Preserve Sphere deferral and Smoothcylinder as the independent anisotropic confirmation scene. [Failure and V2 proposal](results/publication_gate32/failed-v1/RESULTS.md)

The Bear 10k history supports a same-geometry training-budget follow-up. Prioritize an exact continuation to the existing 100k schedule with a bounded 8k restoration replay gate and matched held evaluation. The 10k endpoint remains immutable. If replay cannot establish compatible state restoration, use a fresh 100k history from the authenticated initialization under separate approval. [100k feasibility and work proposal](results/publication_gate32/bear-material-100k-preparation/CONTINUATION.md)

## Gate 32 V2 · rare stability activity and observer parity

V2 completed the .3 mask stability pair and stopped before Adam return 750 in .1/3. Across 22 saved probes both stability gradients were zero. The .3 pair's coarse SDFs diverged after 500, and the lower-stability arm had a single above-threshold inner witness on the fixed-grid snapshot at 750. Sparse probes cannot resolve transient gradient activity. Retain the first-1k hypothesis. Before any further history, use a CPU source/fixture check of the native loss sum and preserve failing residual and hinge witnesses under the original acceptance check. Keep the archived 300k Bear geometry, Sphere deferral, Smoothcylinder confirmation and controlled matched appearance acquisitions. [Stopped V2 and saved-prefix analysis](results/publication_gate32/failed-v2/RESULTS.md)

The separate Bear 100k extension is ready for exact approval. Its 8k replay must establish state equivalence before the 10k checkpoint is mounted. [Executable material continuation](results/publication_gate32/bear-material-100k-preparation/EXECUTION_PROPOSAL.md)

## Gate 32 V3 preparation · foreground and background supervision

The saved Bear probes show persistent opposition between foreground and background opacity gradients on shared SDF parameters. At the reference initialization the combined norm is 1.589, versus 2.115 for the sum of norms. By step 499 the combined norm is about 18% of the sum in both .3-mask arms. Prioritize an isolated foreground-only, background-only and combined supervision comparison with reliable matching masks, paired initialization, separate opacity entropy and fixed tray/body scoring. The gradient evidence motivates this comparison. The historical detail failures still have no component-level causal attribution.

The prepared V3 batch reuses the two complete .3 histories and runs the failed .1/3 cell first, with paired diagnostics at pre-update 749 and an all-update stability ledger. It evaluates the remaining factorial cells only after the first history clears the mandatory gate. Bear 100k readiness is independent. [Gradient diagnosis and V3 proposal](results/publication_gate32/diagnostic-repair-v3/REPORT.md)

## Gate 32 V3 verified · isolate inner stability normalization

Prioritize one matched comparison that changes the inner normalization near its scalar mean-hinge switch and keeps the weak-mask stability schedule and native objective otherwise fixed. Gate 32 V3 reproduced the V2 gradient-gate failure with the legacy observer at the same forward/backward site, while the native-weighted observer passed. All-update measurements showed 41 brief inner activations across four fresh histories, including a rare gradient spike below the scalar switch. Early held silhouette gains accompanied worse depth in some tray cohorts. Use separate tray/body accuracy and support, and keep the archived 300k recipe frozen. Consider a full endpoint only after isolating the normalization effect. Retain foreground/background decomposition and independent confirmation as follow-ups. Sphere admission remains pending and Smoothcylinder remains reserved. [Verified Gate 32 factorial](results/publication_gate32/recovery-v3/RESULTS.md)

The 100k Bear extension delivered modest held-view improvements with divergent estimated material distributions and substantial light redistribution on the fixed receiving mesh. Preserve the 10k and 100k endpoints. Prioritize geometry and calibrated physical validation over an additional training-budget extension. [Bear 100k comparison](results/publication_gate32/bear-material-extension-100k-v1/RESULTS.md)

## Gate 33 · one normalization test before full-endpoint geometry

The next short experiment is one 1k history against the verified m01-s3 control. It replaces the discontinuous inner mean-hinge denominator with 1.001, retaining native outer stability and both opacity objectives. Preserve Gate 32's actual iteration-749 spike as the reference and distinguish the analytic 1001-fold counterfactual from the new trajectory. After this test, prioritize one 300k comparison driven by the mechanism evidence and tray/body accuracy. The fallback is foreground-only versus the existing combined Gate 31 history. Keep background-only as a subsequent isolated scope contrast. Historical mask schedules could differ beyond the first 1k and are a separate intervention. [Gate 33 freeze and 300k plan](protocols/BEAR_INNER_STABILITY_GATE33_V1.md)

Retain independent curvature and opacity-loss contrasts, matched isotropic/anisotropic acquisitions and anisotropy-aware appearance with explicit photometric-gradient fidelity checks. Retain Sphere pending independent reference authentication and Smoothcylinder as the correct historical anisotropic scene and later confirmation candidate. Preserve the 10k and 100k Bear endpoints. Reuse the accepted 100k material recipe on eligible improved receiving geometry, with reference-scan material recovery as a separate diagnostic. Preserve official NeRO comparisons and matched material-representation ablations. Further budget extensions on the existing Bear mesh do not address its verified tray geometry and physical-identifiability limits.

## Gate 33 result · prioritize one matched full endpoint

Gate 33 changes the first active below-switch weighted loss at iteration 724 and yields a substantially different Adam and SDF trajectory. At 1k the continuous variant has fewer excess hits and smaller supported tray-floor depth errors but more missing support and worse body depth. Prioritize the .1/3 original and continuous 300k contrast, using Gate 31 as context. The researcher reports that stronger stability improved eventual tray recovery. Preserve that hypothesis and isolate coefficient, normalization, duration/annealing, and mask strength/duration as distinct factors. Stronger continuous stability, a longer stability schedule, and foreground-only versus combined opacity supervision remain conditional. Keep independent Sphere and Smoothcylinder confirmation and preserve both Bear material endpoints. Prefer exact continuation only with verified native successor parity. Otherwise run fresh matched histories. [Gate 33 outcomes](results/publication_gate33/complete-v1/RESULTS.md) · [Full-endpoint proposal](results/publication_gate33/complete-v1/FULL_ENDPOINT.md)

## Gate 34 · compare final Bear geometry

Proceed with the prepared fresh .1/3 normalization pair at 300k after exact approval. The diagnostic window ends at the first natural 1k gate. Keep separate tray recess, wall, relief and coverage measures. Preserve the researcher’s hypothesis that stronger stability helps eventual tray recovery and keep the accepted Gate 31 geometry and Bear 10k/100k materials. The next conditional questions are stronger continuous stability, longer stability duration, longer weak-mask schedules, foreground/background decomposition, and curvature/opacity contributions. Keep Sphere authentication pending and Smoothcylinder reserved for independent confirmation. [Gate 34 freeze and primary criteria](protocols/BEAR_FULL_ENDPOINT_GATE34_V1.md)

The Gate 34 archive investigation supports the 150k matched screen before a possible 300k comparison. Keep the original LR horizon. Preserve both 150k states and the actual second ray order. A future one-update replay against the retained 149k witness can test exact restoration before continuing either arm. Gate 31 at 300k is contextual. Late historical rim/floor changes make final conclusions conditional on a full-budget test if needed. [Preview evidence](results/publication_gate34/preview-audit-v1/REPORT.md) · [Continuation design](protocols/BEAR_GEOMETRY_SCREEN_GATE34_V2.md)

Gate 34 V2 reached runtime and cache admission, then stopped with zero scientific work when the generated binding used the renderer derivative before assigning it. Correct only the context-entry order and test the actual binding with CPU stand-ins before a fresh approval. The paired 150k screen remains the immediate scientific priority, with continuation and other scientific contrasts deferred until both endpoints exist. [Failure and correction scope](results/publication_gate34/failed-v2/REPORT.md)

Gate 34 V3 verifies that the 1k normalization trajectories yield different local support and body accuracy at 150k while preserving a substantial shared tray defect. Prioritize a matched foreground-only versus combined 150k study. Keep stronger continuous stability as a separate contrast given the researcher's reported historical tray benefit from strong stability. Defer longer stability and weak-mask windows until there is a clearer intervention. Preserve both hashed 149k/150k captures and successor records for an optional continuation if the full-budget ranking becomes necessary. The late CPU shuffle states differed across arms. Record realized ray-order agreement in follow-up designs. [Completed screen and ranked opportunities](results/publication_gate34/complete-v3/RESULTS.md)

## Gate 35 · screen stability strength and curvature

The researcher reports that the original thesis foreground-only reconstruction also missed the Bear tray. Deprioritize removing the background contribution as a first intervention. Use the authenticated Gate 34 A control for two matched 150k histories with original normalization. C changes only stability from 3 to 10. D preserves the curvature forward and random draws while zeroing its optimized weight. Stronger stability's reported historical benefit and the role of curvature remain hypotheses. [Gate 35 protocol](protocols/BEAR_GEOMETRY_REGULARIZATION_GATE35_V1.md)

1. If both isolated changes improve tray concavity and detail with acceptable coverage and body accuracy, add stability 10 plus curvature off as the fourth factorial cell. Keep the same budget and report interactions.
2. If C improves detail, compare stronger continuous stability separately from longer stability supervision. Prioritize the coefficient-versus-normalization distinction before extending the stability window.
3. If D improves detail with an accuracy or coverage cost, prioritize a fixed annealed curvature schedule or near-surface support, guided by the observed late and off-surface probes. Consider scale-aware or robust curvature if the small-displacement clamp dominates. Uncertainty-adaptive curvature requires additional evidence that fixed support and scheduling are insufficient.
4. Retain longer weak-mask schedules and foreground/background decomposition as lower-priority controlled contrasts. Confirm promising geometry changes on an independent scene before claiming transfer. Sphere awaits reference authentication and Smoothcylinder remains reserved.

Gate 35 completed the two isolated screens. The stronger original-normalization arm improved body depth but increased tray-recess bias and created a localized relief strip. Curvature-off improved typical body depth and held coverage, with essentially unchanged recess and worse upper-tail completeness. Preserve both verified 149k/150k states and successor witnesses. Their second shuffle RNG states and realized ray order differ from A. [Results and continuation evidence](results/publication_gate35/complete-v1/RESULTS.md)

1. Prioritize a single scale-aware, near-surface curvature control after an analytic derivative and displacement check. The observed clamp saturation and weak weighted gradients motivate measuring the intended geometric signal. Use the fixed scan metrics and a specified ray-order policy. D remains the zero-weight comparator.
2. Keep stronger continuous stability conditional on the historical tray-recovery hypothesis. Distinguish coefficient, normalization and duration. Authenticate any historical successful tray recipe before attributing its improvement to stability. Extended duration remains a different lower-priority question.
3. Defer the combined factorial cell and continuation of the present arms because neither isolated change restored the tray. Keep annealing, robust penalties, uncertainty adaptation, longer weak-mask schedules and foreground/background decomposition as separate candidates. Confirm a promising intervention independently. Sphere reference authentication remains pending and Smoothcylinder remains reserved.

## Gate 36 · learned normals and complementary appearance modeling

Gate 35 remains single-seed screening evidence. Retain A and D as geometry controls. Defer the combined stability/curvature cell, 300k continuations, stronger continuous stability and curvature redesign. Prioritize frozen StableNormal feasibility on Bear and paired Bell lighting, then a shorter matched geometry-training design only if signed errors, coverage and cross-view behavior support a useful prior. Keep RGB-only prior inputs and use reference geometry solely for evaluation. [Gate 36 freeze and proposal](protocols/STABLENORMAL_FEASIBILITY_GATE36_V1.md)

High-priority complementary direction: combine an anisotropic Beckmann BRDF integration LUT with anisotropic directional encoding in the geometry stage. Use tangent-frame axis and width-swap symmetries, a stable isotropic limit, and explicit treatment of horizon/visibility. Compare an ASG-to-vMF directional route, a compact BRDF preintegration and major-axis environment filtering or anisotropic LTC before choosing an encoder. ShinyNeRF motivates encoded outgoing directionality, AniSDF motivates an anisotropic appearance field on neural SDF surfaces, and Weier/Belcour's tangent-plane covariance and Xu et al.'s ASG integration motivate efficient lobe handling. These methods use different BRDF or lighting approximations. Validate both forward radiance and derivatives with respect to normals, tangent direction and widths against the accepted deterministic Beckmann reference before considering geometry optimization. Separate LUT and directional effects and preserve the current Gate 27 and blocked integrated-SPD evidence. [ShinyNeRF](https://arxiv.org/abs/2512.21692) · [AniSDF](https://arxiv.org/abs/2410.01202) · [Weier and Belcour](https://belcour.github.io/blog/research/publication/2020/06/30/brdf-aniso-layered.html) · [Xu et al.](https://cseweb.ucsd.edu/~ravir/274/15/papers/a209-xu.pdf) · [Anisotropic LTC](https://arxiv.org/abs/2203.11904) · [Major-axis environment filtering](https://doi.org/10.1111/cgf.15233)
