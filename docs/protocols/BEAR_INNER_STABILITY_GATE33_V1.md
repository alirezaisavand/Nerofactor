# Gate 33 · Isolate Bear's inner stability normalization

**PROCEED after exact execution approval.** Prepare one fresh 1,000-update continuous-normalization history against the verified Gate 32 V3 m01-s3 control. Preserve the admitted Gate 31 geometry and both Bear material endpoints. [Gate 32 factorial](../results/publication_gate32/recovery-v3/RESULTS.md) · [Bear 10k/100k comparison](../results/publication_gate32/bear-material-extension-100k-v1/RESULTS.md)

## Established evidence

The authenticated material continuation raised common-support held PSNR from 15.56 to 15.89 dB and SSIM from .295 to .359 while substantially changing estimated material and light. Camera 49 shaded RMSE was .15919 at 10k and .16036 at 100k. Late fitting losses changed little. The tray floor had the largest regional appearance RMSE and the largest regional sum of squared proxy-linear errors at 100k. There is no calibrated physical truth for these estimates. Another training-budget extension on the same mesh is a lower priority.

The six-cell Bear factorial showed an early mask × stability interaction at the tested seed. Each within-mask pair matched at the captured grids through 500 and diverged later. Four all-update inventories recorded 41 positive inner updates, including four with mean hinge below the scalar switch. At pre-update 749 of m01-s3, one of 49 candidates violated the inner bound. Mean hinge was 7.491e-6, resulting in the .001 legacy denominator. Weighted inner gradient L2 was 199.517 against .328 combined mask and .355 RGB. On the same graph V3's native-weighted check passed and the legacy diagnostic failed at the original acceptance rule. These observations implicate a rare, strong stability gradient. They do not isolate its downstream effect or establish the best final geometry.

## Single intervention

For the mean inner hinge \(h\), replace division by \(\mathbf{1}[h>10^{-5}]+0.001\) with division by \(1.001\). The constant is constructed in the scalar's native tensor dtype and device. Keep the native mean, original hinge and radii, empty-candidate zero, and outer reduction. Keep the weak mask .1 and stability 3 schedule, combined foreground/background loss, SDF initialization, all other objectives, original renderer, 6033 seed, paired ray inventory, Adam and 300k learning-rate horizon. The original SDF term still ends at 1k. The variant is scoped to the active loss method. The authoritative G files remain byte-identical. [Scientific variant](../../scientific_variants/geometry_inner_stability_gate33.py)

For identical below-threshold samples and coefficient \(w_t\), the derivatives with respect to \(h\) are \(w_t/0.001\) and \(w_t/1.001\). The legacy multiplier is 1001 times the continuous one. This preserves the above-threshold scale and removes the jump at the positive mean-hinge switch. On the *identical archived graph* at iteration 749, scaling the measured inner gradient alone gives a counterfactual norm of about .1993. The prospective run can have different earlier updates, geometry-dependent samples, hinges or gradient directions. Its actual gradient must be measured. The operation leaves the original clamp at zero and the empty case intact.

## Matched diagnostics and file-only comparison

Use the same eight native-weighted probes and six 64³ snapshots. Keep the acceptance limit `1e-8 + 2e-4 × sum of weighted component norms`. A mandatory failure seals the original V3 gradient residual, per-parameter summaries and RNG witnesses before stopping. There is no paired legacy reverse at 749 and no extra activation-triggered reverse. The native-weighted observer still captures the actual variant graph at 749 and measures both weighted and unweighted term norms, combined mask/RGB/stability norms and the Adam moments and SDF displacement.

Log 1,000 rows from detached existing forward outputs. The inner ledger records the actual denominator, or no division for empty support, and separately records the original switch count as a counterfactual on the treatment points. Keep candidate counts, positive and above-threshold counts, mean and maximum hinges, and raw and actual weighted losses. Verify the exact chronology, original weight schedule, constant denominator arithmetic, counterfactual threshold classification, unchanged outer count and frozen-probe ledger correspondence. Compare positive-update durations and distributions from the saved mean/max hinge statistics, including iteration 749 and the archived control's actual branch.

Independently bind the verified control's original source, freeze, authorization, exit records, receipt, stability ledger, initial arrays, six snapshots and saved scores. Its checkpoint identity comes from the accepted receipt and verifier. No historical checkpoint content is needed. Its already verified scan metrics are reused on the same ten fixed cameras and definitions. Score only the fresh snapshots against the same scan, with whole-object overlap, missing and excess support, same-ray depth and signed normals, surface accuracy/completeness, negative SDF volume and the fixed tray floor, inner wall, rim and body cohorts. Keep each error denominator and all missing rays. Publish paired deltas at every snapshot and both observer origins. Control data stay outside native mounts. [Frozen Gate 32 scoring definitions](BEAR_INITIALIZATION_GATE32_V1.md)

## Exact execution proposal

| Binding | Value |
| --- | --- |
| Execution source | Clean published commit containing this protocol and freeze |
| Protocol | `bear-inner-stability-gate33-v1` |
| Freeze | `docs/protocols/BEAR_INNER_STABILITY_GATE33_V1.freeze.json` |
| Freeze SHA-256 | `49fcc25629b3cc2b724f05ad71b4359177b6c2d51f1c075c680c3b6b74403ca7` |
| Fresh output | `/home/isavand/paper/evidence/bear-inner-stability-gate33-v1-a7e915b3e94b4a8887dfc1625dcb2f1f` |
| Image | `sha256:40024bfedce45251e359d6af63f26bf5a497136d2916d8b06046cc09b5f45331` |
| Pinned geometry source | `79252178e65914ad1acbc14790b1514f276bfea0` |
| Launcher | `experiments/run_bear_inner_stability_gate33.sh` |

After explicit approval, generate the exact authorization with `experiments.bear_inner_stability_gate33.plan` and `authorization`. Supply it as `BEAR_GATE33_AUTH` to the tracked launcher, from outside the persistent tmux server's cgroup. The host uses the existing frozen Python interpreter throughout. The launch authenticates the clean source, immutable acquisition and exact image before the short run. Continue automatically through the natural 1k lifecycle and file-only scoring. Stop on the first mandatory failure, preserve partials and do not retry.

- One fresh history with 1,000 updates, 512,000 training rays and 81,920,000 training sample slots. One native 1k validation with 49,152 rays and 7,864,320 slots. One owned CPU checkpoint roundtrip.
- At most 64 fixed component reverse sweeps, six coarse snapshots with 1,572,864 SDF points, 768 fit-panel rays and 122,880 panel slots. Exactly six coarse extraction slots and 1,000 stability rows reporting on at most 81,920 existing points per row.
- One fresh-cell offline comparison with at most 11,796,480 raster ray positions and 3,000,000 nearest-distance queries. Reuse the original control results. Zero original checkpoint deserializations, additional geometry histories, additional appearance rendering or material steps.
- A100 GPU 0, four CPUs, 128 GiB RAM with no swap, 75% CUDA allocator, 256 PIDs, 4 GiB shared memory, 4 GiB native outputs and at least 32 GiB available storage. Preserve the 1,800/1,860-second per-arm inner/outer watchdogs and 30-second kill grace. Use 1,800 seconds for the single-cell verifier and 3,800 seconds overall.

CPU checks exercise the pinned loss and actual observer/ledger boundary below and above the switch, at zero and away from the clamp, on empty support and at the 1k omission boundary. The fixtures compare the derivative, outer loss and Adam trajectory outside the intervention. Frozen source staging and control authentication use only file access and CPU fixtures. The native history still requires approval.

## Prospective 300k decision

Keep 300k as the next primary geometry endpoint after this mechanism test. If the paired run shows a meaningful trajectory difference consistent with suppressing rare inner pulses, prepare one matched normalization comparison at 300k using the same weak-mask/stability initialization in both arms. Use fresh histories unless a separately approved exact restart is established. Keep the post-1k schedule and all other objectives identical. The existing Gate 31 geometry remains the accepted practical reference. Its different initial mask strength makes it a contextual benchmark for that pair. If Gate 33 isolates a gradient effect with little evidence of a geometry-relevant difference, prioritize one fresh foreground-only 300k history against Gate 31's completed combined-mask reference. Remove only the direct background term, keeping the separate opacity penalty, original foreground reduction and admitted masks. Then consider background-only if the first contrast still leaves the scope effect unresolved.

Before any launch, freeze tray recess depth and profile, floor detail, inner walls, rim/body accuracy, signed-normal and displacement tails, common-support and missing/excess metrics. Keep natural checkpoint trajectories and the full endpoint. Neither early silhouette IoU nor coarse geometry selects a winner. Historical source includes weaker schedules extending to 5k and beyond, including .1-start ramps through 10k, 20k or 30k. Those comparisons have no producing-run authentication. A future longer mask-schedule intervention must be labeled separately from the Gate 32/33 first-1k changes. Original thesis foreground-only supervision was designed for precision-first incomplete masks. It is a defensible decomposition control for admitted Bear masks and a distinct assumption for any scene with uncertain background labels. [Historical schedule audit](../results/publication_gate31/historical-geometry-loss-audit/CROSS_OBJECT_REPORT.md)
