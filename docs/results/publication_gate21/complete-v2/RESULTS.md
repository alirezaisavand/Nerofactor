# Gate 21 · Diffuse-white in joint anisotropic recovery

**PROCEED with the original Final-Ambient-Joint recipe.** Keep the .01 diffuse-white prior for the next Bell joint-recovery experiment. Removing it improved the learned light-map score and orientation, but increased held base-color MAE by **50%** and independent RGB RMSE under unseen light by **48%**. True-L1 rendering also worsened on all five held cameras. The small error reduction when rendering with the fitted light was accompanied by substantially stronger material–light compensation. [Comparison figure](held-three-lights.pdf) · [Machine-readable scores](independent-scores.csv) · [Artifact manifest](publication-manifest.json)

## Matched control and endpoint

The sole optimization change was omission of the original diffuse-white term. The no-white arm completed 10,000 updates with identical physical initialization, learned-light initialization, Bell Oracle geometry, L1 exposures, observation support, sampling tapes, optimizer and remaining priors. The training verifier initially stopped on an absent receipt field. The separate admission verified all 19,233 outputs, the exact generated .01 diagnostic calculation, all six logged white probes and every saved objective. The held-only continuation used those numeric material and light exports, zero checkpoint loads, and the frozen corrected BVH, integration and convergence. Both native phases exited zero and cleaned up. Training, continuation and the Gate 20 control retain their own identities. [Training admission](../training-admission-v1/admission.json) · [Held-only protocol](../../../protocols/BELL_REGULARIZATION_GATE21_HELD_V2.md)

| Held metric at fixed step 10,000 | White | Without white |
| --- | ---: | ---: |
| Relative Q median / p95 / p99 | .10514 / .20498 / .23762 | .10611 / .20521 / .24056 |
| Sorted major / minor width MAE | .02004 / .00866 | .02025 / .00878 |
| Major / minor signed width bias | −.01343 / −.00406 | −.01319 / −.00446 |
| Median normalized anisotropy gap | .46907 | .47107 |
| Individually eligible orientation rows | 18,402 | 18,425 |
| Common-eligible orientation median / p95 / p99 | .842° / 3.148° / 5.832° | .755° / 2.709° / 5.129° |
| Base-color / metallicity MAE | .02192 / .02250 | .03290 / .02101 |
| Learned light relative L2, raw / gain-aligned | .30992 / .29129 | .27845 / .25936 |
| Native fitting / validation / held RGB RMSE, ×10⁻³ | 1.082 / .967 / 1.052 | 1.057 / .957 / 1.028 |

Common-eligible orientation uses 18,401 held observations. Q and width differences were small at 10k, with somewhat worse tails after removal. In the 548 near-isotropic truth rows Q p95 moved from .1812 to .1851. It moved from .1907 to .1892 in the 2,657 fitting-covered rows without nearby highlights and from .2232 to .2271 in the 66 grazing rows. The 2k/4k/6k held Q medians were 1.773/1.704/.415 with white and 1.793/1.810/.682 without it. No-white briefly had lower Q error at 8k (.123 vs .139); the decision uses the fixed 10k endpoints. Mean photometric loss above the Charbonnier floor over the final 500 updates was 8.74e−5 with white and 8.60e−5 without it. [Training trajectories](joint-trajectories.pdf) · [Physical endpoint and trajectory data](physical-and-light.json)

The spherical light means were [.15072, .15065, .15081] with white and [.14962, .16174, .14980] without it, against L1 [.13989, .14648, .16736]. Removing white allowed chromatic variation and reduced both angular map errors, but the mean became too green relative to L1. Held mean signed base-color bias moved from [−.02670, −.01421, +.02486] to [−.02312, −.04744, +.02815], in the opposite direction to the green light change. At the final training probe the counterfactual white gradient on the directional MLP had norm .01207, versus .000646 for the photometric gradient on the same parameters. With white these norms were .00942 and .00148. The matched intervention and fixed-material light substitution establish the recovery and compensation effects. The probe magnitudes alone do not identify an optimizer mechanism. [Light maps](illumination-endpoints.pdf) · [Execution and diagnostic witnesses](verified-diagnostics.json)

## Independent relighting and compensation

Linear RMSE ×10⁻³ on 19,516 common held foreground observations. Both estimated-light predictions are compared with true L1. True L1 and the reserved third light are substituted at fixed recovered materials.

| Held condition | White RGB / diffuse / specular | Without white RGB / diffuse / specular | RGB change |
| --- | ---: | ---: | ---: |
| Estimated light against true L1 | .932 / .956 / 1.181 | .905 / .913 / 1.126 | −2.9% |
| True L1 against true L1 | 3.072 / 2.531 / 1.315 | 4.489 / 3.643 / 1.467 | +46.1% |
| Unseen third light against third light | 3.587 / 2.818 / 1.720 | 5.321 / 4.049 / 1.936 | +48.3% |

No-white’s estimated-light RGB was slightly better on all five held cameras. Its true-L1 RGB was **43–49% worse** and unseen-light RGB **47–53% worse** across those same cameras. Diffuse error increased more than specular error under the substituted lights. The diffuse–specular residual cross term on the third light increased from 1.97e−6 to 8.17e−6 in squared linear units, so their errors also reinforced one another more strongly. These component results are consistent with worse color recovery alongside a small change in Q. They do not isolate the effect of color from the changes in the other material parameters. [Per-camera and cohort scores](independent-scores.csv)

The material–light cross term is twice the average product of the RGB material residual under true L1 and the RGB change when the same materials use the learned light. It moved from **−1.79e−5** to **−3.94e−5** after removal. The learned light lowered pixelwise squared error relative to true L1 at 19,354 of 19,516 rows with white and 19,466 without it. Replacing the learned light with true L1 raised pooled RGB RMSE by **3.30×** with white and **4.96×** without it. Better directional light-map accuracy can coexist with worse radiometric compensation at the observed surfaces. The intervention demonstrates greater compensation on this acquisition after removal. Color and light calibration remain underdetermined in general.

The held pool covers 81,920 raster pixels, with 62,074 known background pixels and 330 undefined foreground rows. The known-raster denominator is 81,590. Distance and normal exclusions are 232 and 146 with overlap. No observations fail the facing check. Known-raster true-L1 RGB RMSE was 1.502e−3 with white and 2.195e−3 without it. The corresponding third-light values were 1.755e−3 and 2.602e−3. The 330 undefined rows stay excluded from these raster scores.

## Relationship to the Donut factorial

Bell agrees with free-light **D2 → D5** on the degradation in color and material recovery after white is removed. The D5 failure was more severe. Donut held Q p95 rose from .702 to 1.013 and learned light relative L2 worsened from .185 to 1.083. On Bell Q changed little and learned light-map error improved, yet independent transfer deteriorated. In calibrated **D3 → D4**, fixing the three RGB means supplied a separate constraint. Removing white under that condition improved held Q p95 from .870 to .782 and held RGB relative L2 from .242 to .134. This context dependence supports keeping white for the present free-light Bell recipe. Bell is one paired seed and one acquisition. [Donut factorial](../../../DONUT_KURT_DIFFUSE_WHITE_ABLATION_V1_RESULTS.md)

## Numerical checks and next experiment

The held verifier replayed the five saved camera integrations and their visibility counts. The 32,768-direction learned-light reload matched exactly. All 45 camera/light/component convergence gates passed, with largest coarse–fine absolute difference 8.28e−4 and largest relative L2 8.23e−4. No observations required refinement. Pooled two-grid RGB contrast RMSE was 1.70e−6 under true L1 and 6.08e−7 under the third light for no-white, well below the between-recipe differences. The candidate training phase took 2,663.3 s, versus 2,660.5 s for the archived control. The held phase took 603.2 s and used 6,395,002,880 shadow directions. [Receipts and uncertainty](verified-diagnostics.json)

Prioritize one authenticated geometry reconstruction from the **same calibrated RGB acquisition** used to fit joint materials and illumination. Freeze image identities, camera splits, exposure and image-derived mask confidence before geometry training. Start from the accepted pinned geometry implementation and explicitly identify any mask- or appearance-model derivative. Carry the verified mesh into Final-Ambient-Joint with white, and reserve a distinct light for transfer evaluation. Keep oracle geometry and materials evaluation-only for the practical pipeline. Reuse the archived Oracle history as a recipe reference where the observations overlap, and label any fitting-support differences before attributing errors to geometry. Establish usable geometry and equivalent support before spending a second material-training budget. Retain anisotropy-aware geometry as a prospective method development direction.

Defer the isolated all-proposal energy denominator, the count-stable specular prior and improved area-aware, boundary-aware transported Q. Gate 21 provides no motivation for a coefficient sweep or a new light calibration ablation. [Regularization reconciliation](../../../protocols/BELL_REGULARIZATION_GATE21_V1.md)
