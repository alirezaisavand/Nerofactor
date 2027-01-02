# Smoothcylinder stereo feasibility

**The frozen run completed and verified. The acquired depths are insufficient for supervision.** Some sampled cap depths were closer to the reference than original T-A at the same pixels, but cap support was sparse and the depth tail remained large. No region passed admission. Keep original T-A as the baseline and preserve the previously verified mixed consensus-guided result.

## Accuracy and spatial support

Of 8,713 accepted estimates, 5,820 hit reference foreground and 2,893 fell outside it. Foreground precision was **66.80%**, below the 90% requirement. Overall coverage was 5,820/212,312 (2.74%) of reference foreground at the frozen pixel centers. The depth table reports medians across qualifying cameras of the per-camera absolute axial median and p90 on the same valid pixels. Depth units are scene units.

| Region | Accepted foreground / reference | Occupied / eligible cells | Common pixels | Stereo median / p90 | Original T-A median / p90 | Passing / eligible views |
|---|---:|---:|---:|---:|---:|---:|
| Cap | 2,098 / 114,070 (1.84%) | 26 / 128 | 2,098 | .03594 / .07295 | .06245 / .07472 | 0 / 8 |
| Sidewall | 492 / 81,185 (0.61%) | 12 / 96 | 490 | .02489 / .04642 | .00361 / .00674 | 0 / 7 |
| Rim | 3,230 / 17,057 (18.94%) | 47 / 90 | 3,056 | .00231 / .00869 | .00145 / .00595 | 2 / 8 |

The cap improved in six of eight receivers on common support, with a .02153 median paired camera-level reduction in absolute median axial error when including all nonempty common sets. All eight cap views failed the frozen gate. The best cap view covered only 3.06%, and the camera-median stereo p90 was .07295 against the .030 per-view threshold. The figure shows narrow rim strips and isolated cap clusters. The better placement of some clusters does not establish broadly correct cap depth. Sidewall depth was worse than T-A in every camera with common support. The rim was the strongest stereo region by coverage and absolute error, but the two passing rim views were still insufficient for admission and did not improve the paired median overall.

The lanes produced 55,134 and 46,477 positive estimates. They overlapped at 30,408 pixels, agreed in depth at 17,322, and passed the entire reciprocal filter at 8,713, all before any reference evaluation. Even after reciprocal validation, agreeing estimates can represent true scene background rather than the object. No foreground mask entered construction.

## View-dependent appearance

For evaluation only, bin the median luma change at reference points with depth-verified visibility in at least two sources per lane. Each cell reports final accepted estimates divided by the count of qualified points in that bin. There were 10,199 foreground points without enough qualified source views for this comparison.

| Region | Luma change < .05 | .05–.15 | ≥ .15 |
|---|---:|---:|---:|
| All foreground | 2,673 / 87,717 (3.05%) | 1,894 / 67,178 (2.82%) | 876 / 47,218 (1.86%) |
| Cap | 614 / 40,755 (1.51%) | 846 / 43,604 (1.94%) | 638 / 29,711 (2.15%) |
| Sidewall | 181 / 40,507 (0.45%) | 47 / 17,593 (0.27%) | 0 / 13,469 (0%) |
| Rim | 1,878 / 6,455 (29.09%) | 1,001 / 5,981 (16.74%) | 238 / 4,038 (5.89%) |

On the sidewall, lane A found more initial matches in the highest-change cohort than in the lowest (20.22% versus 2.78%), yet cross-lane depth agreement fell from 0.90% to 0.22%, and none survived the final checks in the highest bin. This is consistent with view-dependent appearance creating plausible photometric matches that fail geometric verification. Rim acceptance also fell sharply with brightness change. Cap acceptance did not follow that pattern, and remained below 2.2% in every bin. The luma cohorts are descriptive. Texture, viewing angle and the fronto-parallel patch model can also affect support, and the experiment does not isolate specular transport as a cause.

## Execution and decision

The frozen CPU job completed 61 maps and eight target captures. Acquisition took 54.99 s and offline evaluation 7.87 s. There were 243,264 reciprocal attempts and 1,036,800 T-A evaluation rays. The launcher exited zero, and all 61 raw map files and eight target arrays passed file-only identity checks. The original criteria, abstentions and archived baselines were preserved. There were no retries, GPU calls or optimizer updates.

Do not use this depth inventory for geometry supervision. The evidence is specific to this bounded photometric plane sweep. For the current Smoothcylinder acquisition, no tested prior has yet supplied reliable, distributed absolute cap placement while preserving sidewall and rim. Retain the persistent cap improvements from orientation consensus as positive regional evidence.

[Depth, appearance and error panels](stereo-feasibility.png) · [Per-camera metrics](evaluation.json) · [Verification](verification.json)
