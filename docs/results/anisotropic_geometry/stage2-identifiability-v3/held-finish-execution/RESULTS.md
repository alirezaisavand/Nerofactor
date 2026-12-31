# Sphere V3 ten-camera factorial results

The held-only continuation completed all seven missing C-L cases. File-only verification replayed the 33 archived converged cases and the seven continuation ledgers. Camera-40 pixel 23350 converged at level 19, reducing its maximum component difference from .003751 to .000588. Across the seven new cases, the maximum gate values were .002996 absolute and .001965 relative L2 against the frozen .003 and .002 limits. The A100 worker used 3,527,802,880 new direction slots, 10,583,408,640 light-direction slots and 1,680 material predictions in 363.80 s. It loaded one numeric endpoint and performed zero optimizer updates or checkpoint reads.

## Material recovery on 2,800 common observations

| Arm | Relative Q median / p95 / p99 | Major / minor medians | Joint width saturation | Common orientation p95 | Red base-color signed bias | Metallic signed bias |
|---|---:|---:|---:|---:|---:|---:|
| B-K | .60003 / .60209 / .61064 | 1.00000 / .06369 | 0/2800 | 1.53° | −.03466 | −.03903 |
| B-L | .60009 / .60148 / .71726 | .99999 / .04110 | 2628/2800 | 1.61° | +.19989 | +.01055 |
| C-K | .60004 / .60189 / .93341 | 1.00000 / .04552 | 1245/2800 | 1.59° | +.19993 | −.21698 |
| C-L | .60017 / .61460 / .90337 | 1.00000 / .04001 | 2372/2800 | 1.75° | +.19413 | −.16645 |

Common orientation support is 2,773/2,800. Authored major and minor widths are .79057 and .07906. Under matched Beckmann data and fixed known HDR, B-K still saturated the major width on 2,787/2,800 observations. It had zero saturated minor widths, the best Q p99 and the most accurate orientation on common support. Learned light under matched Beckmann increased the joint-saturation fraction by .939, and switching to the composite Cycles target at fixed HDR increased it by .445. The interaction was −.536 on this bounded fraction. The joint-saturation outcome is driven by the minor width once major saturation is widespread. Median relative Q remains near .600 across arms, and the tails distinguish recoveries more clearly.

## Independent RGB and compensation

| Arm | Estimated-light vs. Beckmann RGB RMSE | True original HDR RGB RMSE | Rotated HDR RGB RMSE | Fitted-light vs. Cycles RGB RMSE | Gain-aligned HDR relative L2 |
|---|---:|---:|---:|---:|---:|
| B-K | .01422 | .01422 | .01344 | .18961 | ≈0 |
| B-L | .01111 | .02905 | .03070 | .18709 | .92858 |
| C-K | .04190 | .04190 | .04059 | .17528 | ≈0 |
| C-L | .26062 | .03884 | .03862 | .12653 | .99557 |

With matching Beckmann targets, freeing the light improves estimated-light reconstruction by .00311 RGB RMSE while increasing rotated-HDR error by .01727, about 129%. The material–light cross term is −13.82 across 8,400 RGB scalars, consistent with compensation. With Cycles targets, freeing the light improves fitted-light reconstruction from .17528 to .12653. Specular RMSE falls from .18801 to .11778 while diffuse RMSE rises from .04219 to .06973. The unseen HDR benefit for this contrast is smaller, from .04059 to .03862. Learned-light raw relative L2 is .94504 for B-L and 1.44431 for C-L. Their evaluation-only fitted gains are 1.89808 and .08245.

The full panel confirms that learned illumination and target mismatch can exacerbate minor-width saturation and color bias, while neither is necessary for major-width saturation. This is a fixed-seed, single-scene comparison. In the Cycles contrast the BRDF family, finite emitter and indirect transport change together. Gaussians, objectives, support and checkpoints remain bound to the verified V3 histories. The [focused physical-width diagnostic](../held-finish-preparation/B_K_SATURATION.md) remains the next mechanism test, pending separate authorization.

[Frozen factorial tables](REPORT.md) · [Width trajectories and relighting figure](comparison.png) · [Numerical summary](summary.json) · [Verification](verification.json) · [Execution manifest](execution-manifest.json) · [Preserved partial three-camera report](../execution/RESULTS.md)
