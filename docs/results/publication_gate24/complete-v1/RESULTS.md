# Gate 24 · Tensor-aware appearance on the same Bell L1 acquisition

**BLOCKED for downstream material recovery with this candidate.** Gate 24 completed the fixed 300k history. The tensor-aware correction reduced median displacement and missing foreground, while severe normal and displacement errors became more frequent. On identical qualified held pixels, fixed-material specular RMSE increased 2.6% and RGB RMSE increased 4.1%. Native validation PSNR rose from 33.38 to 33.52 dB. Keep the Gate 22 geometry and Gate 23 practical joint recovery as the references.

## Execution and receipt provenance

The 300k history ran at commit `72ff5ac076f94d55ef38ac0d81001854460d9925` with the approved image and freeze. Native training completed all 300,000 optimizer updates and 300 validation calls with cleanup verified. Its common initialization hash matches Gate 22, the added head was zero at initialization, and the native one-step witness records a nonzero head gradient. Input access was limited to 122 fitting and one validation RGB/mask/calibration sets. The 300 legacy validation depth requests used the image-only adapter's scratch placeholders. The completed trainer receipt binds 332 artifacts including all five retained checkpoints.

The initial launcher lived in the VS Code Remote SSH session scope as a direct Codex child. Its process had no controlling TTY and its standard output remained on Codex pipes. The host console ends at update 92,907. Docker independently logged that exact training container exiting with code 0 and being removed after native completion. The original host launcher did not write its training exit-code and absence files. The separate offline admission verifies the native receipts, exact artifact hashes, lifecycle roundtrip and daemon events while retaining the missing records.

The previously unstarted evaluation ran once from a detached host tmux server under the original evaluation container settings and work ceilings. It used the four remaining CPU checkpoint loads at 15k/30k/50k/300k. Evaluation and host verification wrote their own completion evidence. The file-only replay replaced the missing-host-training-record prerequisite with the separate native training and Docker evidence. All numerical and scientific checks retained their original definitions. No optimizer state was restored. Gate 22 and Gate 23 keep their separate historical receipt qualifications. [Native training admission](training-offline-admission.json) · [Original Docker events](train-daemon-events.jsonl)

## Fixed 300k geometry

The geometry comparison includes all 19,822 pixels where both reconstructions and the oracle have a held foreground hit, including invalid physical correspondences. Units for depth and displacement are the original calibrated world units. The maximum displacement improves despite a heavier upper tail.

| Same held foreground pixels | Gate 22 | Gate 24 |
| --- | ---: | ---: |
| Signed-normal error median / p95 / p99 | 1.196° / 5.446° / 16.666° | 1.400° / 5.517° / 17.961° |
| Normal error above 30° | 66 | 88 |
| Signed-depth median | .000300 | .000222 |
| Displacement median / p95 / p99 | .001069 / .004146 / .007965 | .000916 / .004322 / .008881 |
| Displacement above .02 | 41 | 65 |
| Maximum displacement | .6331 | .2885 |

Both geometries pass the inherited silhouette, correspondence and SDF requirements. Gate 24 has one connected component and zero open or nonmanifold edges. All 448 endpoint SDF witnesses are eligible, with zero interior, signed-normal or near-zero-gradient failures. The first-order SDF distance is .000122 at p95 and .000525 at maximum. Held support includes 19,846 oracle hits across 81,920 raster pixels. Invalid common correspondences increased from 85 to 111. The sum of invalid, missing and excess observations rose from 121 to 154.

| Split | Gate 22 / Gate 24 IoU | Gate 22 / Gate 24 valid/oracle | Missing Gate 22 → Gate 24 | Excess Gate 22 → Gate 24 |
| --- | ---: | ---: | ---: | ---: |
| Fitting (122) | .998197 / .998065 | .994210 / .993169 | 656 → 239 | 231 → 714 |
| Validation (1) | .998557 / .997837 | .996149 / .995668 | 3 → 3 | 3 → 6 |
| Held (5) | .998187 / .997837 | .994608 / .994004 | 22 → 8 | 14 → 35 |

Held IoU at 15k/30k/50k/300k was .8681/.9688/.9676/.9982 for Gate 22 and .8637/.9628/.9712/.9978 for Gate 24. The 50k candidate had .6940 valid/oracle coverage against .4843 for Gate 22, but Gate 24's endpoint did not retain that advantage. The result is a matched, single-seed Bell comparison. [Per-camera audit](per-camera.csv) · [Geometry evolution](geometry-evolution.pdf) · [Endpoint raster errors](endpoint-errors.pdf) · [Matched tails](matched-endpoint.pdf)

## Incident visibility and independent fixed-material rendering

382 of the 384 frozen correspondence panel points are valid across both geometries. Across their 48,896 direction pairs, oracle/reconstruction horizon disagreement increased from 538 to 593. On the 24,060 directions above the oracle and both reconstructed tangent planes, visibility disagreements increased from 81 to 89. This paired check measures a sparse valid panel. The full raster accounting retains the two excluded panel points and other correspondence failures.

Rendering used the same analytic receiving-field materials, true L1 and separately recomputed mesh visibility. Each score pools every RGB scalar on the specified support. Values below are linear RMSE ×10⁻³, with relative L2 in parentheses.

| Held support | Points | Diffuse | Specular | Total RGB |
| --- | ---: | ---: | ---: | ---: |
| Gate 22 own | 19,739 | .677 (.01729) | 1.890 (.13309) | 2.051 (.04038) |
| Gate 24 own | 19,727 | .691 (.01763) | 1.974 (.13888) | 2.142 (.04215) |
| Gate 22 identical pixels | 19,687 | .615 (.01570) | 1.876 (.13198) | 2.010 (.03954) |
| Gate 24 identical pixels | 19,687 | .682 (.01741) | 1.925 (.13541) | 2.092 (.04116) |

All 15 view/component quadrature checks passed with zero refinement. The largest coarse-to-fine absolute difference was 0.001583 and largest relative L2 was 0.001125. The paired coarse-to-fine change in the specular residual has RMS 9.48e−6 for Gate 22 and 1.12e−5 for Gate 24, versus a 4.88e−5 increase in the fine-grid specular RMSE. This is a numerical resolution diagnostic. The comparison reserves undefined physical labels for unmatched points and includes their missing/excess status in the full-raster counts. [Pooled comparisons and denominators](comparison.json)

## Directional head and cost

The weight norm grew from zero to .694 at 1k, 3.628 at 15k, 8.661 at 30k, 8.372 at 50k, and 8.857 at 300k. The final sampled weight-gradient norm was 4.82e−5. The learned appearance correction was active throughout the recorded trajectory. Native training took 40,130 s versus 39,173 s for Gate 22 (+2.44%). Peak CUDA allocation rose from 8.004 to 8.063 GB (+0.74%), while RSS was 10.08 GB for both. Evaluation took 1,784 s, including four 512³ grids and 6,464,143,360 independent shadow directions with the same number of BRDF point-directions. The frozen geometry replay completed with zero substantive mismatches. [Head trajectory](directional-head.pdf)

## Scientific decision

The changes that improved recall and typical displacement coexisted with additional excess hits, heavier normal and displacement tails, and worse fixed-material held rendering. The candidate therefore satisfies geometric eligibility but does not meet the scientific rationale for a new joint-recovery run. Preserve the generated geometry-derived inventories as verified evaluation artifacts. They contain 492,172 fitting, 4,158 validation and 19,873 held observations. [Inventory and endpoint identities](handoff-review.json) Retain Gate 23 as the practical reference. This single comparison tests the whole directional-head derivative on Bell and leaves the value of more expressive anisotropic appearance models open.
