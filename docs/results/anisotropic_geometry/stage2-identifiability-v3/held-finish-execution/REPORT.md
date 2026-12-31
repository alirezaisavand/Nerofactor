# Sphere Stage-II material–illumination identifiability

All four histories completed 10,000 updates. The shared fitting panel has 2,848 observations. The independent held comparison has 2,800 Oracle observations and 2,800 on common Cycles support.

| Arm | Relative Q median | Joint saturation | Original HDR RGB RMSE | Novel HDR RGB RMSE | Aligned light relative L2 |
|---|---:|---:|---:|---:|---:|
| B-K | 0.60003 | 0/2800 | 0.01422 | 0.01344 | 0.00000 |
| B-L | 0.60009 | 2628/2800 | 0.02905 | 0.03070 | 0.92858 |
| C-K | 0.60004 | 1245/2800 | 0.04190 | 0.04059 | 0.00000 |
| C-L | 0.60017 | 2372/2800 | 0.03884 | 0.03862 | 0.99557 |

Differences are signed changes from the indicated control. Positive Q or RMSE changes indicate worse recovery.

| Endpoint | Learning under Beckmann | Learning under Cycles | Cycles with fixed HDR | Cycles with learned light | Interaction |
|---|---:|---:|---:|---:|---:|
| Q_median | +0.000063 | +0.000124 | +0.000016 | +0.000077 | +0.000061 |
| Q_p95 | -0.000609 | +0.012704 | -0.000195 | +0.013119 | +0.013313 |
| joint_saturation_fraction | +0.938571 | +0.402500 | +0.444643 | -0.091429 | -0.536071 |
| rotated_Beckmann_RMSE | +0.017266 | -0.001975 | +0.027159 | +0.007919 | -0.019241 |
| raw_light_relative_L2 | +0.945035 | +1.444312 | +0.000000 | +0.499277 | +0.499277 |

The Beckmann targets use the authored numeric roughness, director, color and metallicity. Cycles uses GGX, a finite source and indirect transport. The Cycles contrast measures the combined target mismatch. The known-light and learned-light contrasts retain the original optimizer and regularizers. The fixed-light diffuse-white term has zero material gradient.

Negative material–light cross terms indicate cancellation along the fixed substitution order. A good reconstruction alone does not identify the material field.

[Numerical summaries](summary.json) · [Width trajectories and held relighting](comparison.png)

## Interpretation

Camera 40 pixel 23350 converged at level 19, with maximum absolute component difference 0.00058771 versus 0.00375077 at the original stop.

B-K reached the major-width saturation threshold at 2787/2800 observations under matched data and known light. This rules out a need for learned illumination or target-family mismatch to produce upper-width saturation in this history. The result leaves the training objective, sampling, parameterization and optimizer as candidate mechanisms.

Learning the illumination changed novel-HDR RGB RMSE by +0.017266 with Beckmann targets and -0.001975 with Cycles targets. These contrasts characterize the fixed single-seed recipes on the shared support. The Cycles contrast combines several transport differences.
