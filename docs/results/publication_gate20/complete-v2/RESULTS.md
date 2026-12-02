# Gate 20 · Joint anisotropic material and illumination recovery

**PROCEED.** Final-Ambient-Joint is the strongest supported joint recipe on the frozen Bell Oracle acquisition. It recovered materials and illumination more accurately than D2-Joint, and its RGB error was lower on all five held cameras under all three light conditions. Both recipes jointly fitted material and illumination in ways that hid substantial errors under the fitting light. The matched known-light Ambient control remains stronger for physical recovery and relighting. [Frozen continuation](../../../protocols/BELL_JOINT_MATERIAL_ILLUMINATION_GATE20_V2.md) · [Preserved v1 evidence and D2 stop](../partial-v1/RESULTS.md)

## Design and verified execution

D2 completed exactly 10,000 updates and the five authorized fresh checkpoint roundtrips. The corrected Gate 13 construction binding passed the original signature-aware identity check with the live state unchanged. Both joint histories started from the same directional-light weights and used the original L1 RGB targets. The held phase used the numeric material and light exports of archived v1 Joint Ambient and fresh v2 D2, verified under their original run identities. Both new phases exited zero, their containers were removed, and the file-only verifiers and comparative analysis passed. Gate 16 supplies known-light Ambient and its independent held predictions. [Artifact manifest](publication-manifest.json)

Known Ambient versus Joint Ambient isolates the change to learned illumination under the accepted recipe, including the resulting light gradients and optimizer state. Joint Ambient versus D2 compares complete project recipes. Their material parameterizations, initialization, proposals and chart-specific legacy regularization differ, so their performance difference cannot isolate representation. This is one seed on Oracle geometry with fixed observations. The support restriction originally used Oracle–O1 correspondence and positive facing. The result does not establish robustness under same-acquisition reconstructed geometry.

## Physical recovery

| Held metric at 10,000 updates | Known Ambient | Joint Ambient | Joint D2 |
| --- | ---: | ---: | ---: |
| Relative Q median / p95 / p99 | .0934 / .1784 / .1971 | .1051 / .2050 / .2376 | .4046 / .6222 / .6794 |
| Sorted major / minor width MAE | .01776 / .00815 | .02004 / .00866 | .08079 / .00978 |
| Major / minor mean bias | −.00632 / +.00300 | −.01343 / −.00406 | −.07983 / +.00335 |
| Median normalized anisotropy gap | .4583 | .4691 | .2654 |
| Individual orientation eligibility | 18,426 | 18,402 | 18,141 |
| Base-color / metallicity MAE | .00403 / .02117 | .02192 / .02250 | .03085 / .03167 |
| Native fitting / validation / held RGB RMSE, ×10⁻³ | .989 / .894 / .987 | 1.082 / .967 / 1.052 | 2.094 / 2.103 / 2.165 |

Learning the light raised Ambient’s median Q error by 12.5%, p99 by 20.5%, and base-color MAE by 5.4× relative to known L1. Joint Ambient lowered Q median by 74.0% relative to Joint D2. D2’s large negative major-width bias and smaller gap show anisotropy attenuation even though neither joint history reached the frozen width saturation cutoffs.

On 18,387 common-eligible held rows, known and joint Ambient orientation medians were .949° and .841°, with p95 3.143° and 3.136° and p99 5.142° and 5.782°. For Joint Ambient and D2 on their 17,860 common-eligible rows, medians were .819° and 12.021°, p95 2.574° and 78.669°, and p99 3.967° and 87.968°. In the 548 near-isotropic truth rows, Joint D2 had a lower Q median than Joint Ambient (.0983 vs .1178) and a higher p95 (.2597 vs .1812). In the 2,657 fitting-covered rows without nearby highlights, Q p95 was .161 known, .191 joint Ambient and .673 D2. The grazing cohort has 66 rows, and the zero/one-fitting-view cohorts have one/four rows. [Physical trajectories](physical-trajectory.csv) · [Fixed held cohorts](physical-held-cohorts.csv)

Both joint histories reduced native RGB error sharply before their physical Q estimates improved. Joint Ambient’s Q median went 1.491 → 1.773 → 1.704 at 0/2k/4k, then .415 → .139 → .105. D2 went 1.604 → 2.036 → .695 → .624 → .469 → .405. D2 reached a lower Q median than Joint Ambient at 4k, while its fixed endpoint and tails remained worse. Final-500 mean Charbonnier loss above the original floor was (8.90\times10^{-5}) known, (8.74\times10^{-5}) joint Ambient and (2.31\times10^{-4}) D2. [Trajectory figure](joint-trajectories.pdf) · [Loss and gradient diagnostics](verified-diagnostics.json)

## Recovered illumination and diffuse-white gradients

| Light metric | Joint Ambient | Joint D2 |
| --- | ---: | ---: |
| Solid-angle-weighted relative L2, raw / gain-aligned | .310 / .291 | .379 / .362 |
| Evaluation-only scalar gain | 1.124 | 1.138 |
| Spherical mean RGB | [.15072, .15065, .15081] | [.15679, .15698, .15697] |
| Peak RGB | [1.829, 1.838, 1.855] | [1.795, 1.812, 1.823] |

The L1 mean is [.13989, .14648, .16736] and the peak is [2.816, 2.958, 3.409]. Each learned map began with relative L2 1.202 and improved at every saved checkpoint. Both exhibit peaks within .64°–2.62° of the analytic axes inside the six fixed L1 cones on the archived map grid. Cone-average luminance reached 73%–76% of target for Ambient and 66%–75% for D2. Both estimated lights are nearly achromatic. Joint Ambient’s held mean signed base-color bias was [−.02670, −.01421, +.02486], and D2’s was [−.04246, −.03703, +.01307]. Metallic bias was −.01371 and −.02925, respectively. These observed shifts accompany the light errors. [Light maps](illumination-endpoints.pdf) · [Illumination trajectory](illumination-trajectory.csv) · [Fixed-grid lobe and scalar diagnostics](light-and-scalar-diagnostics.json)

At the 10k probe the unchanged diffuse-white penalty contributed a directional-light gradient norm of .00942 in Joint Ambient and .01038 in D2, respectively 6.36× and 2.70× their photometric light-gradient norms. The photo–white gradient cosine ranged from −.511 to +.378 across the Ambient probes and from +.145 to +.466 across D2’s probes. Under known L1 this penalty has zero parameter gradient. The gradient measurements and paired light replacements support testing the prior as one possible cause of chromatic compensation. They do not isolate its effect from material–light ambiguity, optimization and the learned directional model.

## Independent held reconstruction and relighting

Pooled RGB / diffuse / specular RMSE in units of (10^{-3}), on identical common foreground and original linear exposure. Estimated-light predictions are scored against the original true-L1 acquisition. True L1 and the third light are independently applied to the same recovered materials.

| Evaluation | Known Ambient | Joint Ambient | Joint D2 |
| --- | ---: | ---: | ---: |
| Estimated light versus true L1 | — | .932 / .956 / 1.181 | 2.146 / 1.047 / 2.169 |
| True L1 held-view reconstruction | .795 / .915 / 1.056 | 3.072 / 2.531 / 1.315 | 4.287 / 2.730 / 2.727 |
| Unseen third-light relighting | .768 / 1.119 / 1.426 | 3.587 / 2.818 / 1.720 | 4.317 / 2.930 / 2.138 |

Joint Ambient reduced pooled unseen-light RMSE by 16.9% relative to D2. The unseen-light gap to known Ambient remained large at 4.67× RMSE. All scores use raw rendering. Gain alignment is reported only for the estimated light maps. [Held RGB figure](held-three-lights.pdf) · [Common-scale error maps](held-error-maps.pdf) · [Per-camera and cohort RGB scores](independent-scores.csv)

Holding the recovered material fixed and substituting true L1 raised RGB RMSE by 3.30× for Joint Ambient and 2.00× for D2. Estimated lighting lowered per-pixel squared error at 19,354/19,516 Joint Ambient observations and 18,655/19,516 D2 observations. In squared radiance units, the cross term between the true-L1 material residual and the change from true to estimated light was (-1.790\times10^{-5}) and (-2.897\times10^{-5}), respectively. The estimated lights counteracted much of the image error caused by inaccurate materials. This is controlled evidence of compensation on this acquisition. It does not partition width, orientation, chromaticity and intensity into independent causes.

## Support, convergence and compute

Each training history used 5,120,000 exposures across 483,062 fitting observations, about 10.60 passes. Validation contains 4,091 observations. Across five held rasters there are 19,516 scored foreground rows, 62,074 background pixels and 330 undefined foreground rows out of 81,920 pixels. Full-raster known-support RMSE uses 81,590 pixels. Distance and normal exclusion counts are 232 and 146 with overlap, and the facing count is zero. Coverage keeps the undefined foreground explicit. The physical replay checked 9,120,042 orientation observations, with 24,071 conditioning checks and a maximum conditioned director-dot difference of (4.44\times10^{-16}). The reported orientation values come from the saved-angle convention.

D2’s native compatibility replay passed with zero component failures and pooled relative L2 .00173. The held phase restored both learned-light maps bit-exactly on 32,768 directions per arm. Maximum absolute and pooled relative held coarse–fine discrepancies across individual component gates were .000869 and .000850, below the unchanged .003/.002 limits. No view required refinement. The largest pooled contrast grid RMSE across RGB/diffuse/specular was approximately (1.04\times10^{-5}), far below the observed held differences.

D2 used 2,715.1 s of native phase time, 60,960 shader calls, 45,221,191,680 shadow slots and 30 loss-component reverse sweeps. Archived Joint Ambient used 2,660.5 s versus 1,521.8 s for known Ambient. The separately timed held phase used 1,006.4 s, 6,395,002,880 shadow directions, 12,790,005,760 BRDF and analytic-light point-directions each, and 11,940,555,184 learned-light point-directions. The v2 training and held phases totaled 62.0 minutes before host verification and analysis. [Numerical and resource witnesses](verified-diagnostics.json) · [Run manifest](run-analysis-manifest.json)

## Research decision

Carry Joint Ambient into the practical publication experiment. Compare it on Oracle and authenticated reconstructed geometry using a shared acquisition and a reserved illumination test. The most informative geometry comparison keeps the training acquisition common so normal and visibility errors can be separated from the broad-light-to-L1 acquisition change in the existing O1 evidence. This gives the later anisotropy-aware geometry work measurable targets beyond silhouettes.

The controlled light replacement, persistent chromatic bias and observed white gradients justify one separate matched Ambient diffuse-white ablation, holding the rest of the joint recipe fixed and judging both material recovery and unseen-light transfer. Keep it as a bounded research opportunity. Gate 20 establishes compensation, while attributing it to the prior requires that intervention.
