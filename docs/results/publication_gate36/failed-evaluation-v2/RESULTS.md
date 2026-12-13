# Gate 36 V2 · StableNormal inference verified, geometry evaluation blocked

The replay-first GPU phase completed with exact agreement and sealed all 30 fitting predictions. The single authorized launcher exited with code **1** when the CPU evaluator failed to import Open3D. It stopped before reading a mesh or casting a geometry evaluation ray. The saved V2 predictions are complete and can support a separately authorized CPU-only continuation. [Execution manifest](execution-manifest.json) · [Prediction receipt](predictions.json) · [CPU traceback](evaluate-console.txt)

## Execution and numerical evidence

| Measure | Observation |
| --- | --- |
| Approved source | `930bfb6adb019f82f8e5063c63ffdaaa019f19de` |
| Freeze SHA-256 | `6055fb8512d5d1b1d257fe061339cd007aacc8f4da87f1b9dc9a235d61d396e5` |
| Authorization SHA-256 | `43aac0f55b79c40baddd96eb64e658485bf0b0c49926b4317347d5798431a266` |
| Replay | Bell camera 0 L0, seed 6033. Zero differences across 49,152 components and 16,384 validity flags. Maximum component difference 0. Common-valid angular median, p90, p95 and maximum 0° |
| Frozen calls | 31 total. First Bell 0 L0, its replay, then 29 remaining cases. No additional calls |
| Inventory | 10 Bear predictions at 1024 × 768 and 20 Bell predictions at 128 × 128. All 8,192,000 raw raster vectors are valid and finite, including background. Maximum absolute unit-length error 5.05 × 10⁻⁸ |
| Inference time | 27.19 s summed over 31 timed calls, plus 8.18 s model load. 46.25 s prediction phase wall time including admission, saved arrays and process overhead |
| Replay latency | 1.273 s initial call and 0.882 s replay |
| Peak GPU memory | 8.920 GiB allocated and 10.170 GiB reserved by PyTorch |
| CPU evaluation | Exited 1 after 2.67 s at import. Zero Bear closest-hit rays and zero mutual-visibility rays. Metrics and scored comparison panels were not emitted |
| Retained output | 73,542,376 bytes in the frozen output directory, including the separate replay array. The detached tmux session exited and GPU 0 returned to 1 MiB with no compute process |

| Primary cases | Count | Median | p90 | Range |
| --- | ---: | ---: | ---: | ---: |
| Bear | 10 | 0.821 s | 0.830 s | 0.820–0.879 s |
| Bell | 20 | 0.883 s | 0.885 s | 0.875–1.273 s |
| All primary | 30 | 0.882 s | 0.884 s | 0.820–1.273 s |

The post-run file audit checked the freeze and authorization identities, exact case order, paired Bell seeds, all prediction hashes, stored float32 vectors and boolean masks, and the saved replay comparison. Both replay NPZ files have the same SHA-256. Raw model-coordinate predictions remain in `/home/isavand/paper/evidence/stablenormal-feasibility-gate36-v2-094b40a81bea4b08ba145e0d4bfb5004`. V1 predictions were not used. [Replay receipt](replay.json) · [Per-case telemetry](inference-timings.jsonl) · [Latency and GPU memory plot](inference-profile.pdf) · [Prediction wall timing](predict-time.txt) · [CPU wall timing](evaluate-time.txt)

## CPU blocker and recovery scope

Open3D 0.19.0 imports its ML datasets at package startup. Their scikit-learn dependency reached PyArrow 11.0.0 from the inherited Anaconda site-packages, compiled for NumPy 1.x. The active NumPy 2.2.6 rejected that extension. The traceback ends at `pyarrow.lib` with `ImportError: numpy.core.multiarray failed to import`. A separate import-only CPU process excluded the inherited Anaconda site-packages entry. It imported the same NumPy, Open3D, SciPy, scikit-learn and Matplotlib from the staged host overlay and exposed the CPU `RaycastingScene` API. The frozen environment and original batch artifacts were left intact. [Failed CPU console](evaluate-console.txt) · [Isolated import probe](cpu-import-isolation.txt)

## Scientific disposition

The unscored preview of Bear camera 44 shows a coherent rim and walls, plus floor bands in the model-coordinate field. In this reflective view, those structures motivate the planned comparisons against the scan and A/D, including checking whether the bands follow the scan ridges and whether the walls occupy the right area and orientation. The preview alone cannot resolve tray depth or distinguish reconstructed geometry from appearance-driven structure. On Bell camera 0, both fields show the handle and main surface. Absolute accuracy, lighting sensitivity and uncertainty in the small junction regions require the frozen eligible-pixel analysis at the native 128² resolution. [Unscored prediction preview](unscored-prediction-preview.jpg)

Bear own- and common-support scores for floor, inner walls, rim and body remain pending, as do cross-view agreement and its visibility denominators. Bell's L0/L1 signed accuracy, paired same-pixel difference and weak/strong width-gap, metallic and grazing cohorts also remain pending. This light contrast can measure illumination sensitivity within one anisotropic scene. Cohort associations are descriptive. Inference saved raw model-coordinate vectors and applied no axis selection. The frozen three-sign conversion retains the independent Turbo evidence and the unresolved calibrated convention for the full refiner. Absolute angles under that convention remain provisional. [Frozen scoring and coordinate evidence](../../../protocols/STABLENORMAL_FEASIBILITY_GATE36_V2.md)

**FIX AND PROCEED with CPU-only evaluation.** Bind the next execution to the sealed 30 predictions and exact replay receipt, use a fresh evaluation output directory, and preflight the actual Open3D CPU dependency chain with the inherited Anaconda path excluded. Run the existing scoring definitions and original CPU work limits under separate approval. The current evidence is insufficient to justify curvature replacement or a shorter training study. Decide whether temporary normal supervision merits a matched experiment after the scan-relative wall and floor results and cross-view checks are available. Retain depth ambiguity as a separate question because a local normal field does not determine the absolute tray recess.
