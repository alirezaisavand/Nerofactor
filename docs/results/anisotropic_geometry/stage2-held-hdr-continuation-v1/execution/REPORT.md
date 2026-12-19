# Sphere matched Stage-II material and illumination recovery

Both archived Final-Ambient-Joint histories completed exactly 10,000 updates. Their numeric endpoints were reused in the separate held-only continuation. All continuation numerical and file-only checks passed. The primary comparison uses the authenticated N-A and T-A receiving meshes, the same acquisition and material recipe, and geometry-dependent fitting support.

## Material recovery

| Common qualified support | N-A | T-A |
|---|---:|---:|
| Transported Q median | 0.60005 | 0.60003 |
| Transported Q p95 | 0.60345 | 0.60064 |
| Transported Q p99 | 0.62714 | 0.60224 |
| Receiving Q median | 0.60005 | 0.60003 |
| Major width median | 1.00000 | 1.00000 |
| Minor width median | 0.04081 | 0.04021 |
| Major signed bias mean | 0.20943 | 0.20943 |
| Minor signed bias mean | -0.03083 | -0.03397 |
| Width ratio median | 24.50556 | 24.87105 |
| Geometric mean width median | 0.20201 | 0.20052 |
| Normalized gap median | 0.99668 | 0.99677 |
| Base-color MAE mean | 0.07693 | 0.07693 |
| Metallic signed bias mean | -0.09065 | -0.11364 |
| Individual eligible count | 2789 | 2789 |
| Individual eligible angle p95 (degrees) | 1.831 | 0.759 |
| Common eligible count | 2789 | 2789 |
| Common eligible angle p95 (degrees) | 1.831 | 0.759 |

The common physical support contains 2,789 camera/pixel observations. The source GGX major/minor parameters are .79057/.07906 with ratio 10. Equal Beckmann parameters need not reproduce the GGX lobe, multiple scattering, or components. Width and tensor errors are parameter-equivalent diagnostics. The experiment does not establish calibrated material recovery across different BRDF families.

## Independent rendering and diffuse/specular separation

| HDR-only route | N-A RGB RMSE | T-A RGB RMSE | N-A diffuse | T-A diffuse | N-A specular | T-A specular |
|---|---:|---:|---:|---:|---:|---:|
| Fixed geometry original | 0.01140 | 0.00832 | 0.00020 | 0.00011 | 0.01138 | 0.00830 |
| Fixed geometry rotated | 0.00868 | 0.00699 | 0.00018 | 0.00011 | 0.00866 | 0.00698 |
| Recovered original | 0.03539 | 0.03511 | 0.01479 | 0.01748 | 0.03134 | 0.02948 |
| Recovered rotated | 0.03209 | 0.03400 | 0.01612 | 0.01930 | 0.02747 | 0.02803 |
| Estimated versus fixed Oracle original | 0.17158 | 0.16752 | 0.03021 | 0.03359 | 0.15846 | 0.15273 |

The fixed-material routes use identical authored parameter-equivalent Beckmann material and HDR lighting, isolating the receiving-surface and visibility discrepancy. Recovered-material routes include the consequences of Stage-II fitting. The novel-light comparison uses the held rotated HDR. The full Cycles scene includes a local point emitter and indirect transport and is reported as a separate cross-model comparison.

| Cross-model RGB comparison | N-A RMSE | T-A RMSE |
|---|---:|---:|
| estimated vs Cycles original | 0.06582 | 0.05697 |
| HDR original vs Cycles original | 0.17940 | 0.17640 |
| HDR rotated vs Cycles rotated | 0.17186 | 0.16910 |

T-A changes median transported tensor error by -0.00%, original-light fixed-material RGB RMSE by -27.04%, and rotated-light fixed-material RGB RMSE by -19.45%. The corresponding recovered-material RGB changes are -0.81% and +5.95%. Negative changes favor T-A under the indicated comparison.

T-A improves both fixed-material geometry controls. The physical tensor and recovered relighting metrics have mixed outcomes, so the improvement in geometric transport does not establish a corresponding improvement in the recovered material field.

| Original-HDR RGB residual contribution | N-A | T-A |
|---|---:|---:|
| Geometry squared norm | 1.0879 | 0.57901 |
| Material squared norm | 8.3427 | 9.116 |
| Light squared norm | 232.16 | 214.98 |
| Twice geometry–material inner product | 1.0499 | 0.61628 |
| Twice geometry–light inner product | -4.9402 | -0.66034 |
| Twice material–light inner product | 8.6278 | 10.163 |

The interaction terms quantify constructive and cancelling residuals along the frozen sequence of material and illumination substitutions.

## Illumination and geometry associations

| Metric | N-A | T-A |
|---|---:|---:|
| HDR light relative L2 (raw) | 1.15501 | 1.15389 |
| HDR light relative L2 (aligned) | 0.98712 | 0.98646 |
| Evaluation-only global gain | 0.21056 | 0.21507 |
| Common normal error p95 | 3.42417 | 1.89199 |
| Common displacement p95 | 0.00273 | 0.00104 |

N-A mean RGB base-color parameters are [1.0, 0.0, 1e-05], with signed bias [0.19993, 0.0, -0.03087]. Its metallicity mean is 0.80935. The descriptive geometry/Q rank correlations are 0.15977805257445044 for angular error and 0.17876100856146482 for displacement. Lower-hemisphere observations number 714. The recovered rotated-HDR diffuse/specular residual cross term is 0.12618.

T-A mean RGB base-color parameters are [1.0, 0.0, 1e-05], with signed bias [0.19993, 0.0, -0.03087]. Its metallicity mean is 0.78636. The descriptive geometry/Q rank correlations are 0.054205480078467906 for angular error and 0.049038804044360375 for displacement. Lower-hemisphere observations number 714. The recovered rotated-HDR diffuse/specular residual cross term is -0.019522.

These are repeated held-view observations of a single scene and seed. Association statistics are descriptive. The geometry-derived fitting pools differ slightly, and the light model cannot reproduce finite-source parallax or Cycles indirect transport. Held native versus independent reference errors are not interchangeable.

## Execution and evidence

Native training time was 16.10 min for N-A and 16.25 min for T-A. Total preserved output was 0.024 GiB. Both histories retain the fixed 10k endpoint and five fresh owned roundtrips. The individual receipts give actual work, quadrature, compatibility, resource and cleanup counters.

The paired initializer identities agree: True. The uniform sampling ledgers agree at 10,000/10,000 updates, and Gaussian ledgers agree at 10,000/10,000 updates. Each photometric index stream follows its frozen geometry-specific inventory. Identical random inputs can generate different incident directions as material predictions evolve.

[Material distributions](material-distributions.png) · [Independent held relighting](held-relighting.png) · [Component relighting](component-relighting.png) · [Scene comparisons](scene-reconstruction.png) · [Illumination](illumination.png) · [Illumination trajectory](illumination-trajectory.png) · [Trajectories](trajectories.png) · [Geometry associations](geometry-associations.png)

[Frozen numerical analysis](summary.json) · [Supplemental metrics](supplemental.json) · [Execution manifest](execution-manifest.json)
