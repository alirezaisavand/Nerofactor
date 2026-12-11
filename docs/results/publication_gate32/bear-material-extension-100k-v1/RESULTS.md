# Bear material extension · fixed 10k versus 100k

**PROCEED with the verified evidence.** Extending the same D9-T Final-Ambient-Joint trajectory improved held-photo appearance modestly on the same mesh. Common-support PSNR rose from 15.56 to 15.89 dB, SSIM rose from .295 to .359, and inverse-sRGB proxy RMSE fell from .17667 to .17231. Camera 49 validation RMSE finished slightly higher than at 10k. The learned materials and light changed considerably. Bear has no calibrated material, illumination or relit-image truth for testing the physical estimates. [Verifier](verification.json) · [Numerical results](results.json) · [Matched endpoint details](matched-material-comparison.json)

## Exact continuation and optimization

The isolated replay consumed the 8k checkpoint once and reproduced zero-based iterations 8000 and 8001. Both training rows matched the archived numerical values exactly, including gradients, photometric loss and learning rate. The ordered indices, default CUDA RNG requests and states, and Gaussian seeds and shapes all matched. The 10k archive was mounted only after file-only replay admission. The new continuation executed 90,000 updates, restored RNG and module modes at each validation, and completed all five owned checkpoint roundtrips. Held evaluation read the fresh 100k endpoint once. The two historical loads plus six owned reads exhaust the eight-read allowance. All phase and host exit codes were zero and every container was removed. [Replay admission](replay-admission.json) · [Training receipt](continuation-receipt.json) · [Held receipt](held-receipt.json)

The last 2k-update fitting objective block decreased from .18558 at 10k to .17396 at 100k, a 6.3% decrease. It was .17389 at 80k and .17410 at 90k. Fitting improved early in the extension and changed little across late blocks. Those blocks cover different sampled fitting observations. The repeatedly evaluated camera 49 offers a fixed-support comparison and did not improve on the 10k witness. [Trajectories](material-light-trajectories.pdf)

| Completed updates | Camera 49 shaded linear RMSE | Full-raster linear RMSE | Native RGB standard-error RMS | Spherical mean learned light, RGB |
| ---: | ---: | ---: | ---: | --- |
| 10,000 | .15919 | .40152 | .00064 | 2.053 / 2.127 / 1.950 |
| 20,000 | .16198 | .40176 | .00089 | 2.157 / 2.243 / 2.012 |
| 40,000 | .16097 | .40167 | .00101 | 2.291 / 2.389 / 2.116 |
| 60,000 | .15960 | .40156 | .00120 | 2.480 / 2.595 / 2.283 |
| 80,000 | .15948 | .40155 | .00127 | 2.518 / 2.615 / 2.304 |
| 100,000 | .16036 | .40162 | .00131 | 2.519 / 2.623 / 2.316 |

## Held appearance and geometry

Trace and shading masks matched per pixel across all ten photos and all four proxy-light routes. The 384 × 512 images contain 1,966,080 pixels total. The unchanged geometry shades 348,121, including 341,456 inside historical alpha and 6,665 outside it. Within historical alpha, 1,400 pixels are unshaded. PSNR uses clipped unit-range sRGB. SSIM is pooled by valid 11 × 11 window centers. The linear quantities use inverse-sRGB as a photographic proxy. Full-raster scores use a black alpha-exterior photo target. [RGB and material maps](bear-rgb-material-comparison.pdf)

| Held scope | Pixels | PSNR, 10k → 100k | SSIM, 10k → 100k | Proxy linear RMSE, 10k → 100k | Proxy relative L2, 10k → 100k |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shaded and historical alpha | 341,456 | 15.56 → 15.89 | .295 → .359 | .17667 → .17231 | .56456 → .55063 |
| Historical alpha | 342,856 | 15.39 → 15.71 | .294 → .358 | .17760 → .17328 | .56736 → .55357 |
| Own shaded | 348,121 | 15.02 → 15.33 | .297 → .361 | .17800 → .17359 | .57433 → .56011 |
| Full raster | 1,966,080 | 22.38 → 22.67 | .866 → .878 | .07543 → .07359 | .57704 → .56295 |

On common support, PSNR improved on eight cameras, SSIM on all ten, and proxy linear RMSE on eight. Camera 65 had the largest PSNR and proxy RMSE improvement. Cameras 35 and 55 lost proxy linear accuracy despite improved display metrics. Positive values below mean an increase at 100k. [All camera and support scopes](matched-material-comparison.json)

| Camera | Δ PSNR (dB) | Δ SSIM | Δ proxy linear RMSE | Δ proxy relative L2 |
| ---: | ---: | ---: | ---: | ---: |
| 5 | +.308 | +.070 | −.00236 | −.00876 |
| 15 | +.598 | +.087 | −.00712 | −.02975 |
| 25 | +.438 | +.084 | −.00796 | −.02428 |
| 35 | +.208 | +.044 | +.00229 | +.00945 |
| 45 | +.172 | +.063 | −.00193 | −.00521 |
| 55 | +.140 | +.042 | +.00115 | +.00448 |
| 65 | +.631 | +.095 | −.01571 | −.03738 |
| 75 | −.021 | +.017 | −.00110 | −.00406 |
| 85 | +.278 | +.078 | −.00160 | −.00417 |
| 95 | −.001 | +.007 | −.00116 | −.00448 |

The scan-aligned comparison assigns regions by the same-pixel reference ray and intersects them with photo alpha and the common shading mask. It measures appearance at those image locations. Matching surface-point identity is unavailable on the misreconstructed tray. Body proxy RMSE fell .14089 → .13599 across 194,438 pixels and its PSNR rose .505 dB. The floor remained the largest-error region (.24205 → .23926 across 63,071 pixels, essentially unchanged PSNR). The inner walls moved .14309 → .14236 over 18,330 pixels, and the rim moved .23542 → .22038 over 14,050 pixels. Coverage remained fixed. The receiving mesh scan IoU is 95.97%, with p95 same-ray displacement .1612 and p95 signed normals 80.18°. Its missing recessed tray and floor detail remain limiting. [Authenticated geometry](../../publication_gate31/geometry-v2/RESULTS.md)

## Physical estimates, illumination and proxy relighting

| Estimated quantity on common shaded observations | 10k median [p05, p95] | 100k median [p05, p95] |
| --- | --- | --- |
| Base color R | .0855 [.0362, .1512] | .0865 [.0416, .1633] |
| Base color G | .0843 [.0384, .1477] | .0852 [.0439, .1590] |
| Base color B | .0694 [.0188, .1169] | .0752 [.0249, .1304] |
| Metallicity | .3635 [.3561, .3729] | .6440 [.4528, .8787] |
| Sorted major width | .0617 [.0437, .6365] | .0855 [.0402, .9978] |
| Sorted minor width | .0539 [.0428, .2747] | .0453 [.0401, .9153] |
| Normalized anisotropy gap | .1224 [.0157, .7010] | .2475 [.00247, .9942] |

The major-width upper tail moved close to the permitted upper bound, and the minor-width distribution widened while its median fell. Display eligibility at gap ≥ .1 increased from 196,638 to 205,366. There were 43,474 losses and 52,202 gains. On the 153,164 common-eligible pixels, the median unoriented major-director change was 40.34°, with p95 80.79°. This is change between two estimates, with no orientation labels available.

Mean light increased by 22.7%, 23.3% and 18.8% in R, G and B. Its high radiance tail broadened, with channel p99 from 9.32/9.78/9.22 to 14.00/13.93/13.65 and peak from 22.61/22.61/24.52 to 41.73/40.37/44.03. On the same solid-angle-weighted grid its relative L2 change was .754, or .546 after fitting one descriptive gain of .617 from 100k to 10k. The reshaped light cannot be summarized by scale alone. [Learned illumination](bear-learned-light-comparison.pdf)

Under each endpoint's own estimated light, mean diffuse fell .09947 → .07159, specular rose .09726 → .12244, and total remained near .19. The same-pixel 100k−10k RMSE was .03989 diffuse, .06530 specular and .05777 total. The cross term of the component changes was negative, so their changes partially offset. Material parameters and illumination evolved together. The combination of brighter light, higher metallicity and altered lobe widths alongside modest RGB differences is consistent with compensation, without isolating its causes. Under the same proxy light and geometry, only the learned material field differs. Total inter-endpoint RMSE was .00742 for L1 on camera 5 and .00298 for the third light pooled over cameras 5, 35 and 65. These are view-matched prediction differences, with no real relit target. [Held photo and proxy-light comparisons](bear-held-10k-100k.pdf)

Native eight-draw standard-error RMS on held fitted-light RGB increased .00110 → .00211. Specular dominated the measured variation. Diffuse directions stayed fixed across draws, so near-zero observed diffuse variance excludes any fixed-direction integration bias. The endpoint differences above are descriptive and the native standard-error summaries are per-channel numerical variation, with no statistical inference across cameras.

## Work and recommendation

The trajectory now includes 51.2M fitting exposures over 12,642,236 observations, or 4.05 effective passes. The continuation added 46.08M exposures without counting the 1,024 replay observations twice. The original and continuation training/validation workers used 101,850 shader calls and 80,063,619,072 shadow-ray slots cumulatively. The new replay, continuation and held workers together used 98,778 calls and 77,626,933,248 slots, including 1,966,080 held primary rays. The suffix recorded 225 component reverse sweeps and 163,840 illumination-map directions. Its wall time was 7,939.97 s, with 6.57 GiB peak CUDA allocation and 6.68 GiB peak host RSS. Replay took 11.40 s and held took 214.91 s. [Phase work and receipts](results.json)

Retain 100k as the fixed longer-budget Bear appearance result and preserve 10k as its authenticated control. A further optimization extension is a lower priority. The remaining real-object limitation is geometry of the recessed tray and independent physical validation. Prioritize a controlled geometry intervention and reuse the same material recipe for downstream comparison only after its geometry is verified.
