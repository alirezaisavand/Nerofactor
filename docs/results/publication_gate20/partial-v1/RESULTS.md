# Gate 20 · Verified Ambient endpoint and D2 initialization stop

**FIX AND PROCEED.** Final-Ambient-Joint completed and independently passed the frozen file-only training verifier at 10,000 updates. D2-Joint stopped at its construction identity check with zero shader calls and zero optimizer updates. The launcher exited 1 and recorded both containers absent. The independent three-light phase never started, so Gate 20 remains incomplete. [Frozen protocol](../../../protocols/BELL_JOINT_MATERIAL_ILLUMINATION_GATE20_V1.md) · [Known-light control](../../publication_gate16/complete-v2/RESULTS.md)

## Verified known-versus-learned Ambient recovery

Both histories used seed 6033, the same Bell Oracle geometry, original directional L1 RGB targets and 5,120,000 fitting exposures over 483,062 fitting observations from 122 cameras. Material initialization matched exactly in all 128 step-zero maps, including scalar and tensor predictions. The largest initial native RGB difference was .171, as expected when changing the light. The actual photometric, ordinary RNG and Gaussian tapes and the learning-rate trace matched the control. The comparison includes the consequences of fitting the MLP, including its fresh initialization, optimizer state and gradients through the existing objective.

| Fixed 10k held metric | Known L1 | Learned directional light |
| --- | ---: | ---: |
| Relative Q median / p95 / p99 | .09344 / .17836 / .19712 | .10514 / .20498 / .23762 |
| Major / minor width MAE | .01776 / .00815 | .02004 / .00866 |
| Major / minor mean signed width bias | −.00632 / +.00300 | −.01343 / −.00406 |
| Median normalized anisotropy gap | .45828 | .46907 |
| Individually eligible directors | 18,426 | 18,402 |
| Orientation median / p95 / p99, same 18,387 eligible rows | .949° / 3.143° / 5.142° | .841° / 3.136° / 5.782° |
| Base-color / metallicity MAE | .00403 / .02117 | .02192 / .02250 |
| Native held RGB RMSE | .000987 | .001052 |

The learned-light condition raised median Q error by 12.5%, p99 by 20.5%, and base-color MAE by 5.4×. Orientation held up across most eligible rows, with a lower median and a higher p99. On 548 near-isotropic truth observations, Q p95 rose from .131 to .181 and median predicted gap rose from .025 to .030. On 2,657 observations with nearby fitting coverage and no nearby highlights, Q median improved from .077 to .071 while p95 worsened from .161 to .191. Q p95 rose from .185 to .223 on 66 grazing rows. The zero- and one-fitting-view cohorts contain one and four rows, respectively. [Per-camera, per-split and cohort metrics](partial-summary.json)

Joint Ambient initially fitted RGB while physical recovery deteriorated. Between step 0 and 2k, native held RGB RMSE fell from .1471 to .00889 and median Q error rose from 1.491 to 1.773. By 4k the known-light Q median was .094, while the learned-light median was 1.704. The joint median then fell to .415, .139 and .105 at 6k, 8k and 10k. Mean fitting Charbonnier loss above its original floor in the last 500 updates was (8.74\times10^{-5}) for Joint and (8.90\times10^{-5}) for known-light Ambient. The near-equal late loss did not imply equal physical recovery. [Trajectories](ambient-trajectories.pdf)

## Light recovery and gradient diagnostics

Solid-angle-weighted raw light error fell from 1.202 at step zero to .904, .799, .697, .512 and .310 at successive 2k checkpoints. A single evaluation-only gain of 1.124 reduces the endpoint error to .291. Learned spherical mean RGB was [.15072, .15065, .15081] versus [.13989, .14648, .16736] for L1. Peak RGB was about [1.83, 1.84, 1.85] versus [2.82, 2.96, 3.41]. Within the six predeclared L1 half-width cones, the observed learned peaks lie .64°–2.62° from the analytic axes on the fixed map grid. Cone-average luminance recovered 73%–76% of L1. Directional lobes emerged, while intensity and chromaticity remained biased. [Light maps and native held preview](ambient-illumination-and-native.pdf) · [Cone and color diagnostics](material-light-diagnostics.json)

The unchanged .01 diffuse-white prior has zero parameter gradient under known L1. On Joint Ambient its directional light gradient norm was .00661 at the first update and .00942 at update 10,000. The photometric light-gradient norm at update 10,000 was .00148. Photo–white gradient cosine ranged from −.511 to +.378 across the frozen probes. The nearly gray light and held base-color biases of [−.02670, −.01421, +.02486] are consistent with chromatic compensation. These observations do not establish the prior as the sole cause of the light or material errors.

Native fitting/validation/held RGB RMSE was .000989/.000894/.000987 for the known-light arm and .001082/.000967/.001052 for the learned-light arm. On the held rows, the native diffuse/specular residual cross term was negative in both arms, (−1.19\times10^{-6}) and (−1.31\times10^{-6}) in that order. This shows RGB component cancellation under the respective fitting lights. The controlled material–illumination cancellation calculation requires rendering the same learned material under its estimated and true L1 lights. That calculation, independent true-L1 transfer and third-light relighting are pending.

## Support, numerical verification and work

The primary held set contains 19,516 common observations over five cameras. The 81,920-pixel raster includes 19,846 foreground pixels and 62,074 background pixels. Of the foreground, 330 pixels remain undefined under the frozen oracle-assisted correspondence restriction. Distance and normal reasons tally 232 and 146 with overlap, and no row failed the facing test. The known-support raster denominator is 81,590. Validation and fitting expose 4,091 and 483,062 observations respectively. Geometry was held fixed on Oracle.

Ambient’s native analytic-L1 admission passed with zero component failures, pooled relative L2 .00363 and empirical standard-error L2 .00155 under the original .01688 precision limit. The native held RGB estimator uses eight draws per observation, with pooled empirical standard-error RMS .000372 known and .000309 learned. This is native sampling uncertainty. The independent quadrature convergence gates were never reached. File-only physical replay checked 6,080,028 angle observations, with 22,722 conditioning checks and a maximum conditioned dot delta of (4.44\times10^{-16}), preserving the archived angle values.

Ambient-Joint took 2,660.5 s of native phase time versus 1,521.8 s for the published control, 74.8% longer at the same update and shader-call counts. Each had 60,962 shader calls, 45,221,265,408 shadow-ray slots and 30 loss-component reverse sweeps. The Joint arm completed its five 2k checkpoint roundtrips, 19,233 output identities verified, and peak owned storage was 2.22 GB. D2 stopped after 5.7 s of native phase time. The failed receipt's native cleanup witness is false, with container removal independently recorded by the launcher. [Run identities and receipts](publication-manifest.json)

## D2 stop and continuation decision

The new dispatcher constructed both arms with the Gate 16 historical six-cardinal-lobe configuration. D2 then invoked the Gate 13 signature-projection verifier, which requires the live broad Bell v3 construction configuration. The declared configurations differ only in the unused construction environment. Their expected signatures are distinct. The guard rejected D2 before its initialization-state hash comparison, compatibility shading or optimization, leaving no D2 material or light estimates. [Gate 20 dispatch](../../../../experiments/bell_joint_gate20.py#L199) · [Inherited identity guard](../../../../infrastructure/bell_material_initial_gate13_v2.py#L51)

The smallest correction is to use the Gate 13 construction configuration for D2 only and bind that configuration in its scoped admission and restore guards. The numerical signature projection and learned D2 callback can then retain their original checks. Exercise the actual configuration/identity dispatch in a focused CPU fixture before a separately approved continuation. Reuse the verified Ambient endpoint's numeric material and light exports, complete D2 and the original three-light held evaluation, and keep the v1 evidence intact. The full comparison is needed to determine whether the observed width, color and light errors materially affect relighting. After that, prioritize a practical same-acquisition run on authenticated geometry. Retain anisotropy-aware geometry work focused on normal and incident visibility accuracy, alongside the demonstrated unknown-light recovery limitations.
