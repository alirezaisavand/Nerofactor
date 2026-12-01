# Gate 17 — A localized information-aware update yielded no practical recovery gain

**PROCEED with unmodified Final-Ambient.** The frozen Ambient-Info intervention changed held Q p95 by −0.035% and unseen-light RGB RMSE by −0.21% at 10,000 updates. Training took 106.8 s longer than the archived control (+7.0%). The experiment establishes a verified small effect for this localized, damped intervention on Bell. It does not determine whether another information-aware rule could improve recovery. [Full metrics](summary.json) · [Publication manifest](publication-manifest.json)

## Matched evidence and physical recovery

Ambient-Info and Final-Ambient used the same initialization, known directional L1, oracle geometry, fitting data, priors, optimizer and 5,120,000 main fitting exposures each. The actual photometric-index, default proposal and Gaussian tapes match byte for byte, and the first 500 photometric losses match exactly. Only Ambient-Info adds the fitting-only, normal-transported log-tensor cotangent adjustment. It also incurs the separate probe work. K1 remains an internal project recipe reference and Final-Chart remains the historical representation control. [Frozen method](../../../protocols/BELL_AMBIENT_INFORMATION_GATE17_V1.md) · [Training admission](../training-admission-v1/admission.json)

| Fixed 10k held metric | Final-Ambient | Ambient-Info |
| --- | ---: | ---: |
| Relative Q median / p95 / p99 | .093437 / .178363 / .197124 | .093401 / .178301 / .197011 |
| Relative Q ≤ .05, of 19,516 | 4,036 | 4,053 |
| Sorted major width MAE / signed bias | .017763 / −.006318 | .017743 / −.006325 |
| Sorted minor width MAE / signed bias | .008145 / +.002997 | .008193 / +.003079 |
| Median normalized anisotropy gap | .458278 | .457995 |
| Own-eligible orientation rows | 18,426 | 18,424 |
| Common-eligible orientation median / p95 | .950° / 3.173° | .940° / 3.150° |
| Base-color / metallicity MAE | .004031 / .021175 | .004019 / .021153 |
| Native directional L1 held RGB RMSE | .000986809 | .000986754 |

The angular comparison uses 18,424 common eligible rows at 10k. Minor width MAE and the positive signed-error tail increased slightly, while major width MAE fell slightly. At 2k the intervention's Q p95 was 1.12% higher (.51804 versus .51231). The trajectories nearly coincide from 4k onward. Mean fitting RGB loss above the Charbonnier floor in the final 100 updates is `8.7651e-5` versus `8.7617e-5` for the control. [Trajectories](trajectories.pdf) · [Paired Q changes and probe gains](information-and-recovery.pdf)

For the 3,098 held rows inside a probe neighborhood, Q p95 changes from .192066 to .191950. It rises from .172274 to .172317 on the 16,418 other rows. Near-isotropic Q p95 changes from .131475 to .131241 on 548 rows, and Q p95 changes from .160952 to .160693 on 2,658 rows without nearby fitting highlights. Grazing p95 rises from .185272 to .185575 on 66 rows. These small, mixed changes give little evidence of a focused benefit on difficult regions. [Cohort and per-camera metrics](summary.json)

## Independent L1 and unseen-light evaluation

Both fields are scored on the same 19,516 foreground observations from held cameras 11, 105, 114, 17 and 76. The other 330 oracle foreground rows remain explicitly undefined. The directional L1 condition tests held-view reconstruction. The reserved broad environment rotated +90° about Y tests unseen illumination for both fields.

| Light | Field | Total RGB RMSE | RGB relative L2 | Diffuse RMSE | Specular RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| L1 | Final-Ambient | .000795417 | 1.56242% | .000914609 | .001055602 |
| L1 | Ambient-Info | .000795415 | 1.56242% | .000914778 | .001054658 |
| Unseen | Final-Ambient | .000767787 | 1.34539% | .001119369 | .001426352 |
| Unseen | Ambient-Info | .000766151 | 1.34253% | .001119607 | .001424311 |

The L1 camera differences vary in sign. Unseen-light RGB RMSE improves slightly in all five cameras, with the largest absolute decrease on camera 17 (`3.95e-6`). Specular error falls and diffuse error rises slightly under both lights. The unseen total RGB RMSE decrease is `1.64e-6` on both grids. The L1 decrease is around `1e-9` on both grids. The RMS RGB difference between fields is `5.31e-6` under L1 and `4.21e-6` under unseen light. Changing the grid alters those paired difference arrays by just `2.59e-9` and `1.13e-9` RMS. The unseen signal is reproducible under this resolution check and remains very small in magnitude. [Held light scores](held-lights.pdf) · [Paired numerical diagnostics](paired-diagnostics.json)

## Information, application and runtime

Across 228 cluster/refresh snapshots, all weakest tensor modes were at or below the declared tensor damping, and 68 middle modes were also below it. Median projected eigenvalues, from weak to strong, were `1.04e-7`, `2.63e-5` and `1.84e-4`. Median tensor and nuisance damping were `1.73e-5` and `6.40e-5`. Median pre-taper gains were `1.0049`, `1.0000` and `.6962`. The intervention thus mainly attenuated the strongest mode at the probes. The measured log-coordinate correction norm was 3.84% of the original cotangent norm, with pooled alignment cosine −.192. These diagnostics describe the applied rule. They do not establish the cause of the small recovery change. [Full and projected spectra, damping and gains](paired-diagnostics.json)

The adjustment was applied in 9,500 batches, with positive taper on 814,343 of 4,864,000 post-warm-up exposures (16.74%). Mean taper over those 4,864,000 exposures was .0592. Extra work comprised 684 probe predictions, 44,826,624 independent BRDF point-directions, 2,359,296 incident shadow directions, the same number of analytic environment directions, 684 probe Jacobian sweeps and 19,000 cotangent reverse sweeps. Setup plus refresh took 2.13 s. Median sampled cotangent time was 7.21 ms, excluding the original backward pass with its added log-coordinate term. Native training elapsed time was 1,628.58 s versus 1,521.77 s for the control. The wall-time difference includes execution effects beyond the timed probe and cotangent calls.

## Verification and next decision

The original training container exited 0 and was removed. The original launcher stopped at a file-only artifact-name error. The independent continuation reused the admitted numeric exports, completed in 442.56 s, exited 0 and recorded container removal. The continuation performed zero optimizer updates and zero checkpoint deserializations. For both lights, all camera/component gates passed on the base grids with no refinement. Combined held work was 12,790,005,760 each of shadow, environment and BRDF point-directions. The offline verifier replayed both lights and the original orientation values were retained through conditioning-aware verification. [Original stop and admission](../training-admission-v1/admission.json) · [Held receipt](held-receipt.json)

Keep this exact intervention as a negative ablation. The combination of small changes, limited coverage, one seed, one object and extra compute supports retaining unmodified Final-Ambient for the next main validation. Prioritize a prospectively reserved acquisition on another scene for independent confirmation before further optimizer variants. Retain unknown-light recovery, Ambient on authenticated reconstructed geometry, anisotropy-aware geometry and external comparisons in the backlog. Treat the current Bell held views and third light as development evidence.
