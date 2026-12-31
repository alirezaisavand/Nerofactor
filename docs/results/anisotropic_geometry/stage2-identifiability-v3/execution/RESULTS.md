# Sphere Stage-II V3 execution and partial held comparison

All four 10,000-update histories passed file-only verification. The native HDR derivative correction passed the previously failing update. Independent held rendering stopped at C-L camera 40 under the frozen quadrature criterion. No training was repeated, and all four numeric endpoints and 33 converged camera–arm captures are preserved.

## HDR failure replay and correction

The original B-K replay matched the archived initialization, fitting indices, random tapes and successful update prefix. At zero-based iteration 115, the HDR input hook observed one nonfinite direction adjoint among 677,513 queried rays, with finite incoming RGB adjoints throughout. Its direction was approximately ((2.8285	imes10^{-4},-7.7188	imes10^{-6},-1)), with the original FP32 latitude ratio rounded to (-1). The corrected history used the same recorded random inputs and completed update 116 with finite RGB and direction adjoints for all 677,511 queried rays. The two ray counts reflect different model trajectories under the original and corrected arithmetic. [Replay verification](replay-verification.json) · [Numerical witnesses](summary.json)

V3 reused both verified V2 target datasets byte-for-byte. The four completed histories shared identical recorded fitting-index and proposal ledgers. Total native training time was 46.88 minutes, with 9.03 minutes for B-K, 14.42 for B-L, 9.05 for C-K and 14.38 for C-L. The complete histories used 31,467,012,096 shadow slots and 20 owned checkpoint roundtrips. The diagnostic replay used 91,693,056 additional shadow slots and zero checkpoint reads. [Execution manifest](execution-manifest.json)

## Partial held evaluation

B-K, B-L and C-K converged on all ten cameras. C-L converged on cameras 10, 20 and 30. File-only replay authenticated all completed integration ledgers and reproduced the C-L camera-40 failure at pixel 23350. At the highest frozen level, the first scramble's red specular estimate under the learned light changed from 2.562018 to 2.565769. The absolute difference of .003751 exceeded the .003 ceiling. This is a convergence failure in one captured channel and route. The incomplete camera has no admitted score. The six subsequent C-L cameras did not run. Held execution used 6,017,253,376 direction slots and 16,033,251,328 light-direction slots in 559.13 s. [Stop trace](held-stop.txt)

The table pools the three cameras with converged captures for every arm, with 840 shared Oracle observations and 840 common Cycles foreground observations. This subset is determined by the frozen execution stop. The ten-camera results for B-K, B-L and C-K and the per-camera and component statistics are available in the numerical summary.

| Arm | Relative Q median / p95 / p99 | Major / minor median | Both widths saturated | Common orientation p95 | Original HDR RGB RMSE | Rotated HDR RGB RMSE | Fitted-light vs. Cycles RGB RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| B-K | .60005 / .60347 / .62301 | 1.000 / .06390 | 0 / 840 | 2.00° | .01495 | .01755 | .20269 |
| B-L | .60008 / .60247 / .96899 | 1.000 / .04111 | 748 / 840 | 2.10° | .03122 | .04469 | .20012 |
| C-K | .60006 / .60399 / .98286 | 1.000 / .04455 | 472 / 840 | 1.94° | .04456 | .05292 | .18855 |
| C-L | .60022 / .61992 / .99740 | 1.000 / .04001 | 673 / 840 | 2.03° | .04159 | .05143 | .13585 |

Common orientation eligibility is 823/840. Authored widths are .79057/.07906. The HDR columns compare recovered materials under true direct HDR illumination against the corresponding authored Beckmann references. The final column compares fitted-light predictions against archived full-scene Cycles. [Width trajectories and common-support relighting](comparison.png) · [Numerical summary](summary.json)

## Interpretation

- **Major-width saturation persists under model-matched data and known light.** B-K has 829/840 saturated major widths and zero saturated minor widths. Its validation-panel median major width changes from .322 at 2k to 1.000 at 4k. Transport mismatch and learned illumination are therefore unnecessary for the upper-bound saturation observed here. The experiment does not isolate which property of the optimization recipe drives it.
- **Light freedom and target mismatch both worsen minor-width recovery on the common subset.** Relative to B-K, B-L's median minor width drops from .06390 to .04111 and C-K's drops to .04455. The learned Beckmann arm fits the authored original-light reference better under its own estimated light (.01235 RGB RMSE) than B-K (.01495). Under the independent rotated HDR its error rises from .01755 to .04469. Its original-light material–light cross term is −4.42 on 2,520 RGB scalars, showing substantial residual cancellation.
- **Learned light improves Cycles reconstruction with persistent physical bias.** C-L reduces common-support fitted-light versus Cycles RGB RMSE from .18855 to .13585 relative to C-K. Specular RMSE falls from .20126 to .12857 while diffuse RMSE rises from .04385 to .08302. Its red base-color bias is +.1964 and metallicity bias is −.1979. B-L and C-L have gain-aligned HDR relative L2 errors of .929 and .996. This supports a material–illumination compensation interpretation under the compound Cycles transport mismatch. The experiment does not identify separate BRDF-family and finite-source effects.

These are developmental results from one seed and a partial held comparison. Completing the missing C-L integration under a separately approved remaining-work freeze would establish the planned ten-camera contrasts while reusing the four verified endpoints.
