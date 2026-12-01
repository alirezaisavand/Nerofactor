# Cat diffuse compatibility diagnostic

**PROCEED to separate approval of the v5 remaining-work freeze.** The fixed condition reproduced all 32 archived native RGB draws bit for bit on the original camera-58 panel. The same red and green channels failed at pixel 12857. With randomized diffuse azimuth, total RGB passed the unchanged component, pooled and precision checks on all 24 pixels. Paired specular directions and RGB were byte-identical across conditions. The actual incident RGB and hit masks for the watched specular directions also agreed exactly. [Artifact identities and numerical summary](manifest.json)

## Pixel 12857

Signed values are native mean minus the admitted FP64 fine reference in linear RGB.

| Condition and component | Red | Green | Blue |
| --- | ---: | ---: | ---: |
| Fixed diffuse | +.00139465 | +.00207807 | +.00098504 |
| Rotated diffuse | +.00001205 | +.00001804 | +.00000866 |
| Specular, both | +.00000783 | +.00001079 | +.00000655 |
| Fixed total | +.00140248 | +.00208886 | +.00099159 |
| Rotated total | +.00001988 | +.00002883 | +.00001522 |

The fixed diffuse residual alone exceeded the original total-RGB allowances for red and green. The much smaller specular residual was within its empirical and numerical allowance on both channels. Fine-minus-coarse total-RGB changes were `[3.75e-7, 5.57e-7, 2.58e-7]`. The intervention reduced the red and green total residuals to about 1.4% of their fixed values. The paired intervention identifies the fixed diffuse estimate as the source of the two violations under the frozen renderer. It leaves radial diffuse strata fixed, so it does not establish unbiased diffuse integration.

The watched pixel's native diffuse ray miss fraction was .6328 on the fixed draw and averaged .6296 over rotated draws, with range .6250–.6367. This is a count under the native cosine-weighted samples. The radiance depends on which directions remain visible and their incident light. The retained direction, hit and incident RGB arrays support that distinction without new rays.

## Whole panel and verification

| Total-RGB check | Fixed diffuse | Rotated diffuse |
| --- | ---: | ---: |
| Failing channels | 2 | 0 |
| Maximum mean absolute error | .002089 | .000726 |
| Pooled relative L2 | .009234 | .004152 |
| Pooled difference / limit | .004053 / .019481 | .001822 / .019806 |
| Empirical SE L2 / precision limit | .001772 / .017263 | .001825 / .017263 |

The separate descriptive component checks found fixed diffuse failures at 12857 red/green and 13356 green. Rotated diffuse and the paired specular captures had zero failing channels. Native work was 64 shader calls and 2,359,296 shadow slots in 7.10 seconds with zero optimizer updates. The container exited 0 and was absent. An independent invocation of the committed file-only verifier matched all decisions, identities and per-channel arrays. Thirteen scalar pooled reductions differed by at most `5.21e-18` across host runtimes. No measurement or threshold was changed. The original output contains `analysis.json` with every channel, component, empirical SE and reference-resolution difference. Both native NPZs preserve the watched rays and the full-panel sample hashes.

Use the same 32 seeded azimuth rotations for native admission in Final-Chart, Final-Ambient and K1. Final-Chart has a verified diagnostic witness. Final-Ambient and K1 must each pass their own unchanged numerical admission. The new freeze retains the v4 training objective, draw schedule, evaluation, data, 10k endpoints and total work caps. [V5 protocol](../../../protocols/CAT_INDEPENDENT_CONFIRMATION_GATE18_V5.md)
