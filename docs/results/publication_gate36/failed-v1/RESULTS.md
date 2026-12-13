# Gate 36 V1 · Full StableNormal stopped at deterministic replay

**BLOCKED at replay.** The one approved batch saved all 30 requested full StableNormal fitting predictions. It then ran the prescribed second prediction of Bell camera 0 under L0. The exact equality assertion on the replayed vectors and validity mask failed. The launcher exited with code 1 and stopped before CPU geometry evaluation. [Execution manifest](execution-manifest.json) · [Native traceback](predict-console.txt)

## Execution and retained evidence

| Measure | Observation |
| --- | --- |
| Source and freeze | `b79c231e4513133a1d05faa6cada9ff9a2e583c3`, freeze SHA-256 `4b99167606bb04b28cef76a3ef748992b454b87ad6f63293c0bcc4dd37b49959` |
| Authorization SHA-256 | `1203f69241ee502b8f665f3e70c2a563d72030375c8db0024e46c92f7297d9ec` |
| Full-model calls | 30 first passes and one replay, all reached the end of the model forward |
| Stored inventory | 10 Bear arrays at 1024×768 and 20 Bell arrays at 128², 71,016,944 bytes total |
| Numeric file audit | 8,192,000 valid float32 model-coordinate normals, zero invalid flags, maximum absolute unit-length error 5.05e-8 |
| Timing | 52.15 s launcher wall time. About 45.69 s from prediction log creation to the final traceback, including in-phase admission, loading, inference and file writes |
| Memory and latency | GNU time reports 4,039,112 KiB peak host RSS. The gate failed before the per-image latency and peak GPU allocator receipt was written |
| CPU geometry evaluation | Zero evaluator calls, no geometry metrics and no comparison panels |
| Cleanup | Launcher exit 1 recorded at 20:52:23 UTC. The detached session exited and GPU 0 showed no compute process at the post-run check |

The full recorded output remains at `/home/isavand/paper/evidence/stablenormal-feasibility-gate36-v1-9696d932836e4afe8003502f4aa5f783`. The manifest binds every saved array by filename, camera, input identity, raster size and SHA-256. The post-run audit opened the arrays solely to check integrity, shape, validity flags and normalization. It did not evaluate geometry. The failed comparison combined the vector and mask checks in one assertion. The replay output remained in memory, so the evidence cannot distinguish a vector difference from a mask difference or quantify its magnitude. There was no retry. [Preserved freeze](freeze.json) · [Authorization](authorization.json) · [Host timing](launcher-time.txt)

## Replay failure mechanism

The Gate 36 caller creates a newly seeded CUDA generator per image and passes it to the full pipeline. That controls the pipeline's initial latent draw. The native wrapper seeds the default Torch RNG once during model setup. The pinned heuristic DDIM scheduler also re-noises the predicted sample during the first four refinement steps of the ten-step schedule. That branch calls `torch.randn_like(pred_original_sample)` without a generator, so it consumes the advancing default RNG stream on the sample device. The final Bell-0 replay has the same explicit generator seed as its first pass and arrives after many intervening draws from the default stream. This is a concrete missing RNG binding that can explain the observed exact-replay failure. The comparison retained insufficient information to attribute the numerical difference exclusively to that path. [Frozen caller](../../../../experiments/stablenormal_gate36.py:194) · [Frozen default RNG setup](../../../../experiments/stablenormal_gate36_native.py:29) · [Pinned pipeline generator dispatch](https://github.com/Stable-X/StableNormal/blob/594b934630ab3bc71f35c77d14ec7feb98480cd0/stablenormal/pipeline_stablenormal.py#L644-L651) · [Pinned scheduler re-noising branch](https://github.com/Stable-X/StableNormal/blob/594b934630ab3bc71f35c77d14ec7feb98480cd0/stablenormal/scheduler/heuristics_ddimsampler.py#L193-L209)

The same missing binding matters for the Bell lighting contrast. Equal initial latent seeds for L0 and L1 do not pair the scheduler's re-noising draws. Any L0/L1 difference in the partial predictions would combine illumination sensitivity and uncontrolled scheduler noise. The frozen CPU evaluator remains blocked accordingly.

## Coordinate convention

The frozen transform remains three sign changes from StableNormal's left/up/toward frame to calibrated right/down/away, followed by the world-to-camera rotation applied to row-vector normals. StableNormal's maintainer describes the frame as left-handed while comparing it to DSINE. DSINE's documentation describes its own normals as outward in a right-handed right/down/front frame. The independent FastForks implementation documents and applies the same three sign changes for StableNormal Turbo. Its reference procedure uses the same upstream source revision and YOSO v0-3 weight revision, and its analytic test checks the three-axis conversion. This is independent implementation evidence for the YOSO convention. It leaves independent calibration of the full refinement output unresolved. No signs were inferred from either scene. Absolute angular results from a later full-model evaluation should remain provisional until that remaining convention check is resolved. [StableNormal maintainer's axis note](https://github.com/Stable-X/StableNormal/issues/18) · [DSINE coordinate documentation](https://github.com/baegwangbin/DSINE#about-the-coordinate-system) · [Independent Turbo conversion](https://github.com/kleinicke/fastforks/blob/0d6d8b0a45648665f2cb63c26e6ec2737ec8403a/src/fastforks/depth/models/stablenormal/model.py#L10-L12) · [Pinned reference procedure](https://github.com/kleinicke/fastforks/blob/0d6d8b0a45648665f2cb63c26e6ec2737ec8403a/tools/golden/stablenormal.py#L1-L31)

## Scientific disposition

Bear's scan, A/D, region, common-support and cross-view comparisons remain pending. The run establishes no result about wall recovery, floor ridges, highlight errors or geometry hallucination. Bell's absolute angles and weak/strong anisotropy, metallic and grazing comparisons also remain pending. Bell's native 128² input limit still applies. A controlled lighting result would address appearance sensitivity within the same anisotropic scene, with any association by material cohort remaining descriptive. [Frozen scientific protocol](../../../protocols/STABLENORMAL_FEASIBILITY_GATE36_V1.md)

Keep temporary normal supervision and curvature replacement undecided. The failure measures execution reproducibility and leaves the prior's utility open, including in tray regions where mature body accuracy is irrelevant. The role of depth ambiguity remains a hypothesis. The smallest meaningful next check, under separate explicit approval, is a same-image full-model pair with both RNG streams scoped to the case, while preserving the scheduler arithmetic. Capture both arrays, masks and peak memory before the comparison. If replay passes, a fresh paired inventory can test the geometry question with controlled scheduler noise. No change, rescore or follow-up batch was initiated.
