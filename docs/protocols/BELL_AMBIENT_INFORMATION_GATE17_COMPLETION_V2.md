# Gate 17 v2 — Offline training admission and held-only completion

**FIX AND PROCEED with the unstarted held phase after separate approval.** The v1 Ambient-Info training phase exited 0 and the launcher recorded container removal. The file-only verifier requested `physical-tensor-admission.npz`. The native writer and both verified inventories use `tensor-physical-admission.npz`. The resulting `KeyError` stopped the launcher before it started independent held integration. The v1 freeze, source, output and status records remain intact. The separate admission records the reported verifier failure and the verified native result. [Admission and numeric readback](../results/publication_gate17/training-admission-v1/admission.json)

## File-only training admission

Correct the two artifact lookups in a separate verifier while reusing the original verification logic and captured identities. The saved 10,000 optimizer returns, six evaluation states, five checkpoint artifact identities, native compatibility and tensor admission, corrected illumination maps, all output hashes, work counters, 19 information refreshes, fitting tape, sampling tape and Gaussian tape pass. The first 500 RGB loss values match the Final-Ambient control exactly. All later analysis uses the produced step-10,000 maps. This replay reads numeric arrays, not the contents of any checkpoint. No scientific rendering was used to diagnose the stop.

| Fixed 10k held readback on 19,516 rows | Final-Ambient | Ambient-Info |
| --- | ---: | ---: |
| Relative Q median | .0934374 | .0934008 |
| Relative Q p95 | .1783630 | .1783010 |
| Relative Q p99 | .1971237 | .1970111 |
| Native directional L1 RGB RMSE | .000986809 | .000986754 |

These are tiny differences on the verified physical fields and native evaluation. They give no evidence of a material recovery gain at the tested strength. The aggregate log-coordinate correction norm was 3.84% of the original cotangent norm. The locality rule covered 814,343 of 4,864,000 post-warm-up photometric exposures, with a mean taper of .0592 across those exposures. Reported native elapsed time was 1,628.58 s versus the archived control's 1,521.77 s. Probe setup and refresh accounted for 2.13 s of that wall time. The native elapsed difference includes all execution effects and is an observed comparison, not a GPU-only overhead measurement. Independent L1 and third-light results remain pending. [Frozen v1 scientific plan](BELL_AMBIENT_INFORMATION_GATE17_V1.md)

## Held-only continuation

Mount the hash-bound completed training output and Gate 16 controls read-only. Keep the original corrected image, held inventory, single new endpoint field, L1 and reserved +90° Y light, camera geometry, shared archived references, estimator and convergence bounds. Use the original 256²/512² base grids and bounded refinement, with at most 32 refined rows per camera and 128 per light. Reuse the original numeric exports and the 19,516 common observations. Run the held verifier and final offline analysis with distinct execution provenance for training and independent rendering.

The two held-light conditions together retain the original ceiling of 14,132,183,040 shadow directions, the same number of environment and BRDF point-directions, and 512 MiB of held outputs. Use corrected A100 GPU 0, four CPU threads, 64 GiB RAM without swap, 128 PIDs and 25% CUDA allocator fraction. The held limit is 3,600 s with a 3,540 s inner limit. The file-only verifier has 600 s and analysis has 1,800 s. Bound the whole foreground launch at 6,600 s with 30 s grace and 1 GiB total new output. Keep the same non-root, networkless, read-only input execution. The continuation permits zero new training updates, zero checkpoint loads, zero fitting exposures and no reference generation. Preserve any further failure without retry or extension. [Continuation freeze](BELL_AMBIENT_INFORMATION_GATE17_COMPLETION_V2.freeze.json) · [Held-only launcher](../../experiments/run_bell_information_gate17_completion.sh)
