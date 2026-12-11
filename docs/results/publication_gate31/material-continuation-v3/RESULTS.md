# Gate 31 V3 · Bear material continuation

**Execution and file-only verification passed.** The compatibility-first continuation completed the frozen 10,000-update Final-Ambient-Joint history on the authenticated 300k Bear geometry. All four phase exit codes and the host exit code are zero. The parent geometry, failed V2 receipt, acquisition and scientific recipe retain their original identities. The trainer used the D9-T weak-start variant with seed 6033 and diffuse-white .01, learned directional illumination and zero indirect contribution. Training passed all five checkpoint roundtrips. Held rendering restored the fresh fixed endpoint once and produced ten fitted-light views and four proxy relights. [Verification](verification.json) · [Complete results](results.json)

## Compatibility and optimization

Independent integration converged on all 24 camera-49 compatibility points with no refinements. The coarse/fine relative L2 change was 0.00368% total, 0.00495% diffuse and 0.00126% specular. The 32-draw native estimate passed with zero channel failures, 0.290% pooled relative L2 versus the independent fine integral and maximum channel-mean error 0.000372. Empirical standard-error L2 was 0.001591 against its 0.016794 precision limit. [Native compatibility](compatibility-admission.json) · [Independent convergence](compatibility-independent.json)

The frozen index ledger contains 5,120,000 distinct observations, 40.5% of the 12,642,236-observation fitting pool, or 0.405 effective passes. The photometric objective averaged 0.22277 on the first 2k updates and 0.18558 on the last 2k. The same blocks moved mean fitted base color from (0.450, 0.440, 0.374) to (0.090, 0.088, 0.071) and mean raw predictor widths from (0.557, 0.478) to (0.102, 0.074). The spherical-mean light rose and fluctuated. The final light-gradient probe gave 0.322 for the photometric L2 gradient norm and 0.000499 for the diffuse-white contribution on the outer-light parameters. These measurements describe optimization on the frozen trajectory. The darker fitted color and brighter light are consistent with scale compensation in joint recovery. [Training and light trajectories](material-light-trajectories.pdf) · [Final light map](illumination-10000.png)

| Completed updates | Camera 49 shaded linear RMSE | Camera 49 full-raster linear RMSE | Spherical mean learned light, RGB |
| ---: | ---: | ---: | --- |
| 0 | .18471 | .40385 | .483 / .497 / .520 |
| 2,000 | .16771 | .40226 | .994 / 1.041 / 1.006 |
| 4,000 | .16584 | .40210 | 2.747 / 2.917 / 2.520 |
| 6,000 | .16739 | .40223 | 2.700 / 2.844 / 2.411 |
| 8,000 | .16603 | .40211 | 1.748 / 1.807 / 1.662 |
| 10,000 | .15919 | .40152 | 2.053 / 2.127 / 1.950 |

Shaded validation RMSE fell 13.8% from initialization, with further improvement between 8k and 10k. Full-raster validation RMSE moved by 0.58%. The late decline and limited exposure leave convergence unresolved. Longer training could still change the solution. This run provides no estimate of the resulting benefit, and geometry-induced discrepancies remain on the fixed receiving surface.

All six display previews use fixed exposure. The scientific radiance arrays are indexed in the verifier manifest. [0](illumination-00000.png) · [2k](illumination-02000.png) · [4k](illumination-04000.png) · [6k](illumination-06000.png) · [8k](illumination-08000.png) · [10k](illumination-10000.png)

## Held appearance and estimated fields

The ten held photographs use fixed 384 × 512 rasters. The historical alpha defines the photo scoring region. It is distinct from scan-silhouette evaluation. Across 1,966,080 pixels, 348,121 reconstructed observations were shaded, with zero nonpositive-facing exclusions. Of those, 341,456 overlap the photo alpha and 6,665 are outside it. There are 1,400 unshaded historical-alpha pixels. PSNR uses clipped unit-range sRGB. The linear columns use the inverse-sRGB photographic proxy. SSIM uses 11 × 11 windows fully contained in the named scoring support.

| Frozen held scope | Pixels | PSNR, dB | SSIM | Proxy linear RMSE | Proxy linear relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared shaded with photo alpha | 341,456 | 15.56 | .295 | .17667 | .56456 |
| Historical alpha region | 342,856 | 15.39 | .294 | .17760 | .56736 |
| Own shaded support | 348,121 | 15.02 | .297 | .17800 | .57433 |
| Full raster with photo-alpha background set to black | 1,966,080 | 22.38 | .866 | .07543 | .57704 |

The unmasked photo full-raster PSNR is 4.17 dB when comparing the masked object renderer to photographs that include the scene background. The black-background full-raster PSNR includes a large agreement region beyond the object. Foreground metrics characterize the object appearance more directly. Shared-support PSNR ranges from 13.91 dB on camera 25 to 17.49 dB on camera 75. All per-view counts and scores are in the machine results. [Held figures](bear-held-comparison.pdf) · [Per-view scores](results.json)

| Estimated quantity on 348,121 shaded held observations | Median | 5th–95th percentile |
| --- | --- | --- |
| Linear base color, R | .08549 | .03624–.15123 |
| Linear base color, G | .08429 | .03836–.14774 |
| Linear base color, B | .06936 | .01883–.11690 |
| Metallicity | .36352 | .35614–.37286 |
| Sorted major width | .06175 | .04365–.63654 |
| Sorted minor width | .05386 | .04283–.27474 |
| Normalized anisotropy gap | .12244 | .01574–.70097 |

The major-axis director clears the frozen display gap .1 on 196,638 of 348,121 shaded observations (56.5%). The saved world-space projector is unoriented and exposes the spatial variation of eligible axes. Across shaded observations and RGB channels, the fitted-light diffuse and specular mean intensities are .09947 and .09726. The pooled native standard-error RMS of total RGB is .00110. This is small relative to the photograph residual on shared support. The released scan supplies geometric reference data. No calibrated real material labels, illumination fields or relit photographs are available for evaluating physical accuracy. [Example orientation map](camera-35-orientation.png)

## Proxy relighting and geometry limits

The four substitution routes keep the material and raster support fixed. Their differences from learned-light RGB are .19781 RMSE for camera 5 under L1, and .19987/.19471/.31870 for cameras 5/35/65 under the fixed third light on their shaded supports. The fixed-third images darken substantially at unchanged display radiometry, and camera 65's light-substitution difference is concentrated more strongly in specular than diffuse output (.23798 versus .10137 RMSE). These comparisons demonstrate how the estimated field renders under the specified proxy environments. Their arbitrary relative light scale and the absence of matched real photographs leave relighting fidelity unmeasured. [Camera 5 L1](camera-5-L1.png) · [Camera 65 third light](camera-65-third.png)

The same receiving mesh reaches 95.97% held scan silhouette IoU. Its p95 same-ray displacement is .16120 normalized units and p95 signed normal error is 80.18°. The registered scan and held images show the missing recessed tray and floor detail. Fitted-light views recover coarse shading and specular structure on the body, while tray highlights are broad and misplaced relative to the photographs. Local appearance differences may reflect the missing geometry, estimated material, estimated light or their interaction. The experiment does not isolate their individual contributions. [Parent geometry evaluation](../geometry-v2/RESULTS.md)

## Execution record and research decision

| Native phase | Wall time | Peak CUDA allocated | Peak host RSS | Actual work |
| --- | ---: | ---: | ---: | --- |
| Compatibility | 6.1 s | .02 GiB | 4.96 GiB | 7,864,320 independent directions and the same visibility count, 32 native calls and 1,179,648 shadow slots |
| Material | 943.7 s | 6.75 GiB | 6.62 GiB | 10,000 updates, 11,010 shader calls, 8,639,127,552 shadow slots and 30 component reverse sweeps |
| Held | 215.0 s | 1.81 GiB | 5.13 GiB | 1,966,080 primary rays, 7,936 shader calls and 6,200,868,864 shadow slots |

The verifier binds 1,154 artifact hashes. The endpoint checkpoint SHA-256 is `3878ae6a20eda84352dbdaaeda13165041a8e794f488f0a51579520682cd53cc`. All native phase cleanup receipts record that the phase container was absent after exit. No geometry training, checkpoint loading from a historical history, extraction, segmentation or retries entered V3. [Execution manifest](execution-manifest.json) · [Frozen verification](verification.json)

**PROCEED with the fixed-budget Bear result as practical real-object evidence.** Its held object appearance remains imperfect, and physical recovery is uncalibrated. Preserve the 10k endpoint and prioritize the already prepared first-1,000-update mask × SDF stability investigation on Bear and Sphere for the observed geometry limitation. That design holds the later schedules fixed and treats the archived observations about anisotropy and tray detail as hypotheses. No new experiment is part of this execution. [Historical evidence and prospective design](https://github.com/alirezaisavand/Nerofactor/blob/39d4343c5b8f4494f8fcd847a6b4d12c1fc7e958/docs/results/publication_gate31/historical-geometry-loss-audit/INITIALIZATION_REPORT.md)
