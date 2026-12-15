# Sphere scalar NeRO V2 · native evidence and offline failure

**FIX AND PROCEED with file-only scoring recovery.** V2 completed both 300,000-update scalar NeRO histories, the frozen paired training check, and all six checkpoint extractions. Each endpoint produced the official and shared-policy mesh from a single 512³ SDF field. The last CPU verifier exited with code 1 before casting any scoring rays or computing any distances. The quantitative material-specific geometry decision remains open. [Phase receipts and compact metrics](native-summary.json) · [CPU verifier traceback](verify-console.txt)

## Material identities

Use **isotropic = archived N-A** and **anisotropic = archived N-I**. The Blender acquisition set the anisotropy coefficient to 0 for raw I and 1 for raw A. JSON serialization sorted the arm keys into A, I order. The export loop read those positions and assigned them to I, A directories. For each history, the audit matched all 89 fitting and one validation input RGB rasters exactly against the opposite-named raw render. It also verified the file hashes against the original acquisition and baseline manifests. Both conditions therefore exist in the completed pair. Keep the original arm identifiers, receipts and bytes as execution provenance. Recompute any directional gain profile or arm-resolved acquisition statistic before making material-specific claims from it. The absolute contrast gate and paired uncertainty use differences whose magnitude is invariant to reversal.

| Actual material | Archived arm | Native training | Peak host RSS | Peak CUDA allocated | Checkpoint extraction |
|---|---|---:|---:|---:|---:|
| Isotropic | N-A | 8 h 18 min 06 s | 15.41 GiB | 7.40 GiB | 94.38 s |
| Anisotropic | N-I | 8 h 20 min 06 s | 15.42 GiB | 7.40 GiB | 94.89 s |

The launcher ran for about 17 h 07 min from the staged authorization to host exit. The audit rechecked both native training receipts, retained checkpoint identities without loading them, the six extraction-to-checkpoint bindings and the full extraction artifact hashes. It also confirmed cleanup records and the eight owned reads reported by the native phases. No extra checkpoint load, ray casting, SDF extraction or rendering was needed for this report. [Authorization](authorization.json) · [Native isotropic training](N-A-training.json) · [Native anisotropic training](N-I-training.json) · [Isotropic extraction](N-A-evaluation.json) · [Anisotropic extraction](N-I-evaluation.json)

## Initialization, sampling and appearance

The initial network hash matched. CUDA entry RNG hashes matched at all 300,000 recorded steps. CPU entry RNG hashes first diverged at update 20,002 and differed on 279,999 updates. Ray-index hashes matched through update 202,753, then differed on 97,247 updates. The CPU divergence occurred just after occlusion became active. Later ray divergence coincided with the next shuffle. These timings support reporting the pair as matched in recipe, seed and initialization, with unequal realized ray order after the first shuffle boundary crossing. They do not establish which data-dependent operation changed the CPU RNG. In the first 1,000 updates, the inner stability hinge stayed inactive in both arms. The outer hinge was positive at update 222 for isotropic and at 225, 343 and 360 for anisotropic. Step numbers here are one-based.

| Update | Isotropic PSNR / SSIM | Anisotropic PSNR / SSIM |
|---:|---:|---:|
| 50k | 33.96 dB / .95036 | 28.14 dB / .89127 |
| 150k | 37.04 dB / .96692 | 29.67 dB / .91109 |
| 300k | 36.48 dB / .96823 | 28.80 dB / .90747 |

These native values are for validation camera 5. At 300k, the anisotropic prediction shows an irregular elongated highlight and more background error. The normal tiles are native volume-rendered previews. They do not supply reference-normal errors or full-raster mesh silhouette scores. The figure uses the original Blender frames and archived validation tiles. [All validation steps and stability statistics](native-summary.json)

![Camera 5 at the fixed endpoint, with correct material labels](camera-5-endpoints.jpg)

## Mesh evidence

All six shared-policy meshes have one edge-connected component, zero open boundary edges and zero nonmanifold edges. The official outputs contain the same single component after excluding exact zero-area faces. The official mesh produced zero near-unit-sphere area at every captured endpoint, and neither raw field had negative nodes outside the supported sphere at those endpoints. The two common-policy 300k meshes have 451,184 isotropic and 450,184 anisotropic faces.

At 50k the two center sections are close to the reference with visible deviations. The anisotropic x–z section shows a localized inward dent at negative x and z by 150k, and it persists at 300k. The 300k minimum sampled **vertex** radius is .39562 for anisotropic and .42619 for isotropic, against the reference median radius of .42813. The corresponding median vertex radii are .42781 and .42837. Vertex extrema describe the local radial defect without measuring area-weighted accuracy. The sections suggest a difference during later refinement and give limited evidence about shape formation before 50k. They locate the feature below the equator. Quantifying which reference surface is visible from fitting cameras still requires the frozen visibility calculation. [Mesh counts, cleanup and radial quantiles](native-summary.json)

![Shared-policy mesh cross-sections at 50k, 150k and 300k](mesh-sections.png)

## Offline failure and next decision

The paired training check succeeded but wrote **35,153,164,305 bytes** of JSON after copying and indenting the per-ray validation payload. The final verifier rebuilt the paired comparison in memory and raised `MemoryError` while trying to read the archived comparison as one string under the 64 GiB virtual address limit. The output `analysis/` directory is empty. No value for the symmetric surface-distance penalty, its numerical uncertainty, fitting-visible error or corroborating depth and silhouette metrics was produced. The visual and native diagnostics above support finishing the comparison. They do not establish the frozen geometry penalty.

The next step is one separately approved CPU-only scoring continuation over the saved captures, with bounded reading of the paired evidence and the authenticated material mapping. Apply the original 300k shared-policy criterion using actual isotropic error as the denominator for the 20% margin. Preserve the sampling/faceting uncertainty and corroboration requirements. This finishes the study without repeating training, checkpoint deserialization, dense extraction or RGB rendering. Defer a methodological intervention until that geometry result is available. [CPU-only recovery scope](SCORING_RECOVERY.md)
