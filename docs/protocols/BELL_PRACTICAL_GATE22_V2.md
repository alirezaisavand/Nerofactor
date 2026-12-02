# Gate 22 v2 · Acquisition completion and linear-image masks

**PROCEED under one separately approved continuation.** Complete the remaining acquisition before evaluating the condition for geometry optimization. Preserve the failed v1 execution and its receipts. This continuation changes the prospective image-mask definition and the acquisition capture order. The accepted geometry, radiometric and physical definitions remain pinned by the v1 freeze.

## Fixed acquisition and provenance

Reuse v1 cameras 0–9 byte-for-byte: their ten numerical patches, ten linear rasters and ten sRGB PNGs. The adjacent freeze binds every reused file to the original source, freeze, authorization, failed native receipt and post-failure verified artifact inventory. Copy those thirty files from a read-only mount, check the copy hashes, and retain original provenance in the new receipt.

Render exactly 8,275 unsaved foreground observations across cameras 10–127. Camera 10's 77 observations were computed but never saved in v1. They require fresh integration. Preserve all 506,669 compatible Gate 15 L1 fine RGB values and the 754 saved v1 additions. No new primary geometry rays or archived camera/reference decoding occurs. Use the same admitted safe numeric camera/ray archives, oracle material for synthetic generation, FP64 Kurt quadrature, corrected BVH and independent geometry-specific incident visibility.

Retain the 256²/512² base grids and deterministic 1024²/2048² refinement selection. The original aggregate cap is 128 refined observations and 32 per camera. The ten reused cameras consumed zero refinement. Both new and fully assembled foreground diffuse, specular and total RGB must satisfy the original .003 maximum absolute and .002 pooled relative bounds. Any radiometric/numerical failure stops execution and preserves captures already produced. Before mask diagnostics, serialize the passing new patch, full linear image and original sRGB PNG. No exposure, clipping, altered background, or replacement RGB is permitted.

The completed acquisition has 515,698 foreground observations over 2,097,152 raster pixels, with the original 122 fitting / validation58 / five held split. Masks and truth comparisons cannot affect quadrature, refinement selection or target RGB. The reserved third illumination stays reserved.

## Prospective mask rule and completion boundary

For delivered finite, nonnegative linear RGB, set foreground where any channel is strictly greater than zero. This rule has no adjustable threshold. The G photometric PNG remains the original unit-exposure uint8 sRGB encoding. Its mask is separately encoded from the linear image.

For all 128 cameras, save both uint8-sRGB and linear support counts, true/false positives, false negatives, mismatches, precision, recall and IoU. Save the count of positive linear pixels lost through quantization and the count of reference foreground pixels with exactly black linear RGB. Raw oracle hits are isolated evaluation truth. They never patch training masks or determine segmentation parameters.

Segmentation mismatches are diagnostic during acquisition and do not stop later cameras. The native receipt can therefore certify complete RGB acquisition even when segmentation is insufficient. After file-only acquisition replay, write segmentation-verification.json and acquisition-verified.json before the admission decision. If any linear mask differs from reference support, preserve the completed acquisition and stop before creating the geometry training mount. The saved rasters then support a minimal image-only uncertainty rule or the existing limited SAM2 protocol in a later reviewed task. No camera-10-only scientific milestone is needed.

When every linear mask passes exact support, stage only the original 123 fitting/validation RGB PNGs, their image-derived linear-mask PNGs, and safe calibration. No truth, true illumination, geometry, depth, normal, correspondence, held image or reused execution directory is mounted into geometry training.

## Conditional G lifecycle and material handoff

Reuse the accepted Gate 22 lifecycle implementation and original G source at 79252178e65914ad1acbc14790b1514f276bfea0. This remains an explicitly identified image-mask O1 derivative with the original foreground loss, additive background term coefficient one, original full-ray denominator and schedule. Seed6033, initial fingerprint, architecture, isotropic appearance approximation, all other losses, LR, optimizer and original 300k endpoint remain fixed. The 1k boundary is lifecycle-only. Keep the original intermediate checkpoints and 15k/30k/50k/300k audits.

The wrapper binds the versioned freeze, authorization and acquisition adapter into the actual inherited trainer entry point, including its native finalization and offline verification. It retains the existing image-only validation adapter, extraction policy, exact float32 cleanup, signed normals, numerical and geometry-quality gates, endpoint incident-visibility panel and reconstructed-geometry fitting inventory. No material optimization belongs to this batch. A quality-eligible endpoint yields the actual checkpoint/mesh/pool handoff candidate for Final-Ambient-Joint with diffuse-white .01. Fitting rows use positive-facing reconstructed hits and observed linear RGB, including excess hits and black targets. Oracle correspondence never selects these rows.

## Work and resource limits

The adjacent freeze pins a fresh output path and exact input/source hashes. Launcher experiments/run_bell_practical_gate22_v2.sh uses the corrected image sha256:40024bfedce45251e359d6af63f26bf5a497136d2916d8b06046cc09b5f45331. New acquisition ceilings are 3,382,640,640 shadow directions and the same BRDF point-directions, including the original 128-refinement cap. This reduces baseline work by 247,070,720 directions relative to v1. Reused v1 work retains its original identity. Report the 77 unsaved observations computed by both executions as actual repeated cost.

Retain acquisition 3,600s/1GiB, G training 129,600s/16GiB, four-checkpoint evaluation 7,200s/16GiB, full launcher 144,600s and 30s outer cleanup grace. One A100 GPU0, four CPUs, 128GiB memory/no swap, 256 PIDs, 25% reference and 75% geometry CUDA allocation. Five fresh owned CPU checkpoint loads only: 1k lifecycle plus 15k/30k/50k/300k evaluation. Zero historical checkpoint loads, retries, resumes, horizon extensions, installations or material updates.

Numerical failure and exact-black ambiguity both preserve evidence. Numerical failure stops reference generation. Mask insufficiency stops geometry only after all valid RGB captures and all-camera mask diagnostics have been saved. The next approval must bind the committed v2 source, freeze hash and fresh output root.

## Scientific interpretation

The linear-mask hypothesis is prospective and untested on the unsaved observations. Quantization loss and exact-black ambiguity remain distinct measurable outcomes. A successful synthetic black-background acquisition does not establish robustness to real-object segmentation. Retain broad-light O0/O1 as separate acquisition controls and the Gate 20 Oracle joint history as a controlled recipe reference with different support. Preserve Gate 19 normal/visibility findings and the previously defined practical geometry and joint-recovery interpretation rules. Retain anisotropy-aware G, energy normalization, count-stable specular priors, boundary-aware Q, independent/realistic confirmation and published comparisons as deferred work.
