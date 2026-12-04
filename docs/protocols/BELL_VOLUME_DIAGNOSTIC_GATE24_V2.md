# Gate 24 · Calibration-matched native volumetric diagnostic

The [v1 failure record](../results/publication_gate24/volume-diagnostic-failure-v1/REPORT.md) establishes that the first case stopped before rendering at CUDA camera-ray admission. The [v2 freeze](BELL_VOLUME_DIAGNOSTIC_GATE24_V2.freeze.json) extends the immutable [v1 freeze](BELL_VOLUME_DIAGNOSTIC_GATE24_V1.freeze.json). It reuses the same four checkpoints and order, camera-58 ray inventories, renderer, SDF probes, offline verifier, numerical tolerances, visualizations and resource envelope. The failed launch and Gate 25 remain preserved.

## Camera-only correction

Use the original G camera constructors and the accepted Gate 10.3/Gate 11 CPU camera boundary. Produce origin, direction, near, far and human pose on CPU and transfer all five tensors to CUDA. The same maximum absolute tolerance of 2e-6 applies to CPU and adopted rays against the saved FP64 ray witnesses. Verify the transfer preserves all five arrays exactly.

Save the CPU tensors, default CUDA camera recomputation and adopted tensors plus their reference errors before evaluating ray admission. If the default CUDA prefix fails the tolerance and TF32 was enabled at entry, record one further camera-only recomputation with CUDA matmul TF32 locally disabled. These probes never supply the renderer's rays. Restore the entry arithmetic settings before rendering, including on failures. The file-only verifier independently checks the camera witness hashes, ray errors, conditional probe inventory and the match to the actual render capture.

This is calibration-matched native rendering. Historical GPU camera arithmetic and original batch shapes may differ. The descriptive archived JPEG checks and their agreed thresholds remain as defined in the [v1 protocol](BELL_VOLUME_DIAGNOSTIC_GATE24_V1.md). The four accepted v1 CPU fixtures and three new camera-boundary fixtures pass. The new tests cover the diagnostic-only default CUDA failure, persisted evidence before ray admission fails, and TF32 restoration on a probe exception.

## One corrected execution

Use `experiments/run_bell_volume_gate24_v2.sh` with the exact v2 commit, freeze, authorization record and fresh output. Keep the corrected Docker image, one A100 GPU 0, four CPUs, 64 GiB RAM without swap, 25% allocator fraction, 1,170-second host watchdog plus 30-second grace and 256 MiB total output ceiling. The four cases still allow at most four isolated checkpoint loads, four renders, 440 primary rays, 70,400 final samples, 1,000,000 SDF point-forwards, 170,000 gradient points and 90,000 shaded points. All added work is camera arithmetic on those same ray indices. Stop at the first mandatory failure and preserve the receipts. The accepted authorization covers one corrected run.
