# Sphere matched acquisition V1

> **Material provenance correction.** The raw Blender I and A frames are correctly identified. The export swapped the labels in the sealed training directories and in arm-resolved metrics below. The pairwise contrast gate is invariant to that swap. Use the later pixel-by-pixel audit to interpret the native histories and keep the original seal as execution provenance. [Verified mapping and V2 evidence](../baseline-v2-native-complete/RESULTS.md)


**PROCEED.** Both CPU Cycles acquisitions passed the frozen screen on December 15, 2026. All 218 renders completed, including 100 isotropic, 100 anisotropic and nine repeat renders per material. The launcher and independent file verifier exited with code 0. The verifier checked every sealed file by byte count and SHA-256.

| Quantity | Observed |
|---|---:|
| Launcher wall time | 3 h 10 min 55 s |
| Total render time | 11,369.52 s |
| Median render time | 54.73 s |
| Process peak RSS | 1,699,032 KiB |
| Average CPU use | 1,577% |
| Sealed output bytes | 465,474,220 |
| Fitting cameras passing contrast | 89 of 89 |

The verified seal SHA-256 is `ac8134e0a3fa881f6801facbb47f0db388b8f253fd5882426d07525f360d78d2`. The original rasters are in `/home/isavand/paper/evidence/sphere-matched-v1-63d57532cf944179ba3cdf2f92575614`. The freeze and approved source commit are recorded in the authorization. [Seal](seal.json) · [Execution](execution.json) · [Authorization](authorization.json) · [Render receipts](receipt.jsonl)

The maximum paired repeat RMS over the nine fitting repeat cameras was 0.565, 0.309 and 0.351 RGB codes. The frozen threshold therefore stayed at two codes in every channel. The foreground fraction exceeding it in at least one channel had a fitting-view median of 97.59% and a range of 95.24–99.16%. Median fitting-view foreground RMSE between materials was 42.26, 26.51 and 24.70 RGB codes. Maximum interior-background RMSE by channel was .0610, .0699 and .0606 codes, below the two-code ceiling.

Across fitting views, the median area above half peak was 32,576 isotropic and 28,282 anisotropic pixels. The median horizontal half-peak chord through the brightest pixel was 56 versus 188 pixels. These statistics describe different aspects of the highlight. Foreground RGB channels at either byte rail totaled 15,668,403 isotropic and 10,608,984 anisotropic codes. These rail counts include zeros and endpoints after AgX and quantify display saturation, with pre-display radiance clipping unmeasured. Shared per-channel gain fits left residual differences at all eight sites. Those fits held width fixed. The repeat test measures stochastic variation under the frozen settings, with shared denoiser and display-transform bias outside its scope. [Per-view metrics and patch profiles](summary.json)

![Matched isotropic and anisotropic Sphere renders across five camera elevations](matched-elevations.png)

The two sealed training roots each contain 89 fitting RGBs, one validation RGB and numeric calibration. The 10 held views and reference geometry are evaluation-only. The contrast supports testing for a geometry effect with scalar NeRO. That effect remains unmeasured. [Baseline inputs](baseline-inputs.json) · [Matched baseline protocol proposal](BASELINE.md)
