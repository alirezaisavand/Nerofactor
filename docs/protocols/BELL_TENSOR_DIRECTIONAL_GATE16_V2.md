# Gate 16 v2 — Illumination-map audit and matched tensor comparison

**PROCEED to separate execution approval.** The v1 Final-Chart run stopped at step 0 before its first optimizer update. Its native FP32 illumination export exceeded the relative tolerance when compared with another FP32 implementation. The original freeze, receipt, maps and diagnosis are retained as failure evidence. [Gate 16 v1 stop](../results/publication_gate16/failure-v1/RESULTS.md)

## Audit correction

The native renderer still receives FP32-rounded directions and emits FP32 RGB. The independent audit casts the stored FP64 directions to FP32, promotes those exact values to FP64 without renormalization, and evaluates the analytic environment in FP64. The same calculation runs in native admission and file-only verification. The saved NPZ preserves the original direction grid, native RGB and FP64 reference RGB. Verification reconstructs the reference from the frozen light, checks the precision witness and reproduces the reported pointwise and spherical-area-weighted metrics. The maximum absolute RGB tolerance remains `2e-5` and the relative L2 tolerance remains `2e-6`.

| Reference tested against the saved native map | Maximum absolute RGB difference | Relative L2 | Result |
| --- | ---: | ---: | --- |
| Archived v1 FP32 reference | 1.978874e-5 | 2.202855e-6 | Fail |
| Intended directional L1, FP64 | 1.469362e-5 | 1.664557e-6 | Pass |
| Historical construction light, FP64 | 3.399168 | 1.108339 | Fail |
| Original broad light, FP64 | 3.329173 | 1.645235 | Fail |
| Reserved third light, FP64 | 3.329031 | 1.726446 | Fail |

The replay uses the hash-verified v1 map. CPU tests exercise the actual generated trainer's audit block and finalization binding, and the file-only audit dispatch. They reject an altered reference array, inconsistent reported metrics and a foreign freeze. No native model or scientific render was needed for these checks. [Replay evidence](../results/publication_gate16/preparation-v2/illumination-audit-replay.json)

## Matched experiment and interpretation

Final-Chart and Final-Ambient each run 10,000 updates from the original matched physical initialization. The common tensor renderer, FP32 lighting path, BRDF, K1 optimizer and compatible priors, photometric index stream, Gaussian tapes, diffuse policy and 5,120,000 fitting exposures per arm follow the v1 definition. The two histories reuse all Gate 15 L1 fitting targets and the original oracle-assisted support and splits. Keep the fixed 10k endpoint and retain the full trajectory, physical error distributions, coverage and cohorts. K1-L1 remains the project recipe comparator. Chart and Ambient form the representation-only comparison. [Original scientific protocol](BELL_TENSOR_DIRECTIONAL_GATE16_V1.md)

The independent held evaluation renders the two new endpoint fields under L1 on the original 19,516 observations. Under the reserved +90° Y rotation of the broad environment, evaluate the five recovered fields and true Oracle. Reuse the accepted Gate 15 targets, K1 numeric exports, paired visibility and refinement rules, work ceilings and convergence gates. L1 results for the new pair assess held-view reconstruction. The third light assesses unseen-light relighting for all five fields. The freeze includes no training-reference regeneration, K1 reruns or historical checkpoint loading.

## Execution envelope

| Item | Frozen limit |
| --- | --- |
| Runtime | Corrected A100 GPU 0 image, four CPU threads, 64 GiB RAM without swap, 128 PIDs, 25% CUDA allocator fraction |
| Per arm | 10,000 updates, 60,962 shader calls, 45,221,265,408 shadow slots, 30 component reverse sweeps, two tensor-admission predictor calls and two tensor-admission reverse sweeps |
| Owned checkpoint roundtrips | Five newly written checkpoints per arm, at 2k through 10k |
| Held integration, both lights combined | 14,132,183,040 shadow directions, 14,132,183,040 environment directions and 56,528,732,160 BRDF directions |
| Training phase timeout | 9,000 s per arm, 8,940 s inside the container |
| Held phase timeout | 3,600 s, 3,540 s inside the container |
| File-only work | 600 s per phase verifier and 1,800 s for analysis |
| Whole foreground batch | 25,440 s plus 30 s kill grace |
| Output caps | 8 GiB per arm, 512 MiB held and 17 GiB overall |

The existing execution order is Final-Chart, Final-Ambient, independent held rendering, and file-only analysis. The v2 launcher uses the same read-only source and input mounts, non-root user, network isolation and cleanup checks. A mandatory failure stops the batch and preserves available artifacts. The fresh output path and identities are specified in the freeze. Obtain separate approval for the exact commit, freeze SHA-256, fresh path and ten owned CPU checkpoint roundtrips before any scientific execution. [Freeze](BELL_TENSOR_DIRECTIONAL_GATE16_V2.freeze.json) · [Launcher](../../experiments/run_bell_tensor_gate16_v2.sh)
