# Sphere uniform-width recovery

Both frozen 10k histories and all 20 arm–camera held captures verified. Neither uniform arm saturated a width or recovered the authored anisotropy. Direct projected widths did not improve material recovery or independent relighting over D9 in this matched run. B-K remains the strongest supported fixed-HDR recipe.

## Physical recovery and trajectories

| Parameter or error | Authored | Uniform D9 | Uniform Physical | Historical B-K |
|---|---:|---:|---:|---:|
| Major width | .79057 | .58962 | .57547 | 1.00000 |
| Minor width | .07906 | .44585 | .46692 | .06369 |
| Major/minor ratio | 10.00 | 1.322 | 1.232 | 15.701 |
| Signed width error, major / minor | — | −.20095 / +.36679 | −.21510 / +.38787 | +.20943 / −.01537 |
| Relative tensor error, median / p95 | — | .54017 / .54017 | .57948 / .57948 | .60003 / .60209 |
| Linear base color, RGB | .80007 / 0 / .03088 | .66584 / .10240 / .10917 | .66448 / .10270 / .10947 | — |
| Linear base-color MAE, RGB | — | .13424 / .10240 / .07829 | .13559 / .10270 / .07859 | .04319 / .00019 / .00629 |
| Metallicity | .90000 | .82630 | .82507 | — |
| Signed metallicity error | — | −.07370 | −.07493 | −.03903 |
| Held major saturation | — | 0/2,800 | 0/2,800 | 2,787/2,800 |

B-K values are held medians except the reported channel MAE. Both uniform fits used the authored director, so orientation was supplied and is excluded as a recovered quantity. Their tensor errors are effectively constant over the matched held support.

Starting from (.52, .48), the minor width initially grew in both arms. At 4k the major/minor pair was (.5324, .4982) for D9 and (.5300, .5058) for Physical. Both later narrowed their minor widths and widened their major widths. Neither trajectory entered the .995 major or .045 minor saturation regimes at any of the 10,000 updates. At the D9 endpoint, local width derivatives per unit logit were .365 and .283, far from the archived B-K saturated-major derivative of approximately 2.97e-8 at 4k. Camera-5 native validation RMSE fell from .09856 to .04692 for D9 and .04806 for Physical, with limited improvement after 6k. The comparison uses the prespecified 10k endpoint.

## Independent direct rendering

Pooled scene-linear RMSE on 2,800 common Oracle observations across ten cameras, or 8,400 RGB scalars per light and component.

| HDR / component | Uniform D9 | Uniform Physical | Historical B-K |
|---|---:|---:|---:|
| Original total | .04461 | .04503 | .01422 |
| Original diffuse | .00735 | .00746 | .00466 |
| Original specular | .04474 | .04517 | .01619 |
| Rotated total | .04179 | .04220 | .01344 |
| Rotated diffuse | .00663 | .00672 | .00434 |
| Rotated specular | .04188 | .04231 | .01518 |

D9 had slightly lower rotated-HDR error on each held camera. The pooled gap between the uniform arms was about 1% under either HDR. Their much larger difference from B-K was concentrated in specular rendering. The lower tensor medians of the uniform fits coexist with broad minor lobes and approximately threefold worse total held RGB error than B-K. Tensor distance and relighting therefore support different rankings on this test.

## Interpretation

The D9 map is insufficient by itself to reproduce the historical major-width saturation in this uniform, known-director experiment. In particular, projected widths preserve an inward update at the bound, yet neither arm reached the bound and both failed to recover a narrow minor lobe. This points to a shared limitation under the frozen initialization, schedule and objective. The similar color and metallicity biases are consistent with coupled recovery. They do not establish that coupling caused the width errors, and the finite-budget trajectories do not establish a local or global optimum.

B-K shares the acquisition, geometry, light, fitting support and held scoring. It uses a spatial neural field, learns its director, and has different parameter and initialization dynamics. The comparison cannot identify which of those changes led to its earlier major-width saturation or its better renderings. Preserve the fixed-field escape evidence as a separate observation about local conditioning at B-K's saturated state, and retain B-P as the verified negative penalty ablation.

## Execution

Each arm completed 10,000 updates, 5,120,000 photometric exposures, 10,048 native shader calls and 7,866,679,296 shadow slots. The verifier matched the B-K index and explicit Gaussian tapes and confirmed identical default CUDA tapes between the uniform arms. Initial RGB matched exactly. The maximum initial gradient difference was 1.39e-17 and the maximum first nonzero physical width-update difference was 6.38e-15.

Training took 187.43 s for D9 and 180.39 s for Physical. Held rendering took 93.41 s total, with 598,081,536 and 599,261,184 independent direction slots, respectively, and twice as many light slots. The largest final component convergence discrepancies were .000794 absolute and .001986 relative L2. Both phases cleaned up their containers. There were zero checkpoint loads, retries or new truth integrations.

[Width trajectories with B-K context](width-trajectories.png) · [Frozen trajectory and rendering figure](uniform-width.png) · [Per-camera and pooled metrics](summary.json) · [Training verification](training-verification.json) · [Execution manifest](execution-manifest.json)
