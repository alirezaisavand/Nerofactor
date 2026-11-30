# Gate 14 — Bell relighting with recovered geometry and material

**PROCEED.** All four conditions passed verification on the five frozen held-out cameras. Under rotated L2, erroneous material produced substantial specular residuals even on oracle geometry. Recovered O1 had **41.2% higher RGB RMSE** than recovered Oracle against true Oracle. Replacing true O1 material with recovered O1 material worsened pooled RGB error against true Oracle, although the recovered material reduced error locally on 4,584 of 19,516 observations.

## Five matched contrasts

All scores below use 19,516 common foreground observations, linear RGB, exposure 1 and zero indirect light. The light is L2 rotated 45° about normalized (1,1,1). The independent FP64 Kurt integrator used shared world directions and visibility for true and recovered material on each mesh. O1 visibility was traced on O1, and true O1 material was evaluated from the analytic field at O1 hits in its receiving tangent plane. O1 is an authenticated perfect-synthetic-mask-assisted geometry derivative. Gate 13's oracle-assisted correspondence restriction still applies. [Frozen protocol](../../../protocols/BELL_UNSEEN_RELIGHT_GATE14_V1.md) · [Capture repair](../../../protocols/BELL_UNSEEN_RELIGHT_GATE14_V2.md).

| Prediction vs. target | RGB RMSE | Diffuse RMSE | Specular RMSE | RGB relative L2 | Per-point RGB RMSE p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| O1 true vs. Oracle true | .002937 | .000984 | .002654 | 5.77% | .005507 |
| Oracle recovered vs. Oracle true | .003157 | .001061 | .003231 | 6.20% | .006641 |
| O1 recovered vs. O1 true | .003304 | .001087 | .003315 | 6.48% | .006637 |
| O1 recovered vs. Oracle true | .004456 | .001427 | .004274 | 8.75% | .008648 |
| O1 recovered vs. Oracle recovered | .003600 | .000989 | .003383 | 6.98% | .007027 |

Specular RMSE exceeded diffuse RMSE in every contrast. The within-geometry relative specular L2 was 22.76% on Oracle and 23.22% on O1. The pooled within-geometry diffuse/specular residual cosines were −.233 and −.173, respectively. Positive and negative component residuals can cancel in total RGB, so component RMSEs and the five contrast RMSEs cannot be added to decompose joint error. [All components, signed luminance, distributions and scopes](summary.json) · [Empirical error distributions](held-error-distributions.pdf).

| Camera | Common foreground | O1 missing / excess | Cross-geometry undefined | RGB RMSE × 1,000, recovered Oracle vs. true Oracle | RGB RMSE × 1,000, recovered O1 vs. true Oracle |
| --- | ---: | ---: | ---: | ---: | ---: |
| [11](camera-11-comparison.pdf) | 4,307 | 9 / 3 | 73 | 3.168 | 4.199 |
| [105](camera-105-comparison.pdf) | 3,525 | 2 / 4 | 86 | 3.440 | 4.907 |
| [114](camera-114-comparison.pdf) | 3,430 | 6 / 1 | 46 | 2.913 | 4.474 |
| [17](camera-17-comparison.pdf) | 4,305 | 9 / 3 | 61 | 3.099 | 4.277 |
| [76](camera-76-comparison.pdf) | 3,949 | 6 / 5 | 80 | 3.146 | 4.482 |
| Pooled | 19,516 | 32 / 16 | 346 | 3.157 | 4.456 |

Of 81,920 raster pixels, 19,846 hit Oracle and 19,830 hit O1. Of the 19,814 joint hits, 298 failed correspondence, including 232 distance and 146 normal failures with overlap. Facing exclusions were zero. The 298 invalid joint hits plus 32 missing and 16 excess O1 hits account for all 346 undefined pixels in across-mesh comparisons. Known raster support includes 62,058 shared background pixels with equal zero RGB. Within-mesh scores have 81,590 defined pixels on Oracle and 81,606 on O1, leaving 330 and 314 undefined, respectively. Background-inclusive RGB RMSEs in the order of the first table are .001436, .001544, .001616, .002180 and .001761. The common-foreground scores control for denominator differences.

## Width errors, highlights and geometry cohorts

| Fixed 10k material | Receiving Q median / p95 | Major / minor width mean bias | Median recovered gap | Eligible orientation count | Eligible orientation median / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| K1-Oracle | .4639 / .5997 | −.0881 / +.00003 | .231 | 18,968 | 14.94° / 68.10° |
| K1-O1 | .5290 / .6042 | −.1054 / +.0313 | .045 | 0 | Undefined |

The true median normalized gap was .480 on Oracle and .482 on O1. All O1 predictions fell below the .1 eligibility cutoff, with a maximum gap of .0494. O1 underestimated the major width and overestimated the minor width on average. Its recovered material was visibly closer to isotropic, with pooled within-mesh specular RMSE .003315. Oracle retained eligible directors at most points but underestimated major width, had substantial Q error and missed the rotated bright response. The comparison replaces the full material field, including color and metal. It does not isolate the effect of widths, directors or scalar materials. On Oracle and O1, descriptive Spearman correlations of absolute Q error with within-geometry specular error were .298 and .228. Absolute major-width-bias correlations were .175 and .219, and minor-width-bias correlations were .011 and .060. Eligible Oracle orientation error had correlation .208. There was no common eligible subset for an orientation comparison across the recovered meshes.

| Cohort | Count | O1 true vs. Oracle true | Oracle recovered vs. Oracle true | O1 recovered vs. O1 true | O1 recovered vs. Oracle true |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rotated-light highlights | 1,953 | 3.605 | 4.702 | 4.061 | 5.382 |
| Outside rotated-light highlights | 17,563 | 2.526 | 3.023 | 3.221 | 4.132 |
| Original-light highlights | 1,953 | 2.302 | 1.951 | 2.076 | 3.065 |
| Grazing | 99 | 3.189 | 2.848 | 2.691 | 4.226 |
| Normal difference >15° | 272 | 11.006 | 2.370 | 2.762 | 11.905 |
| Displacement >.01 | 771 | 2.981 | 2.702 | 2.689 | 3.729 |
| True Oracle gap <.1 | 548 | 2.552 | 2.341 | 2.375 | 3.438 |
| True O1 gap <.1 | 574 | 2.593 | 2.298 | 2.377 | 3.394 |
| Near open boundary | 0 | Undefined | Undefined | Undefined | Undefined |

The table reports specular RMSE × 1,000. Each highlight cohort is the top decile of true Oracle specular luminance within each camera under the specified light, with ties included. Only 129 observations overlapped between the two cohorts. The recovered Oracle specular residual was larger in absolute units in rotated highlights, although its relative L2 was lower there than outside highlights (15.62% vs. 27.23%). The analogous O1 values were 13.73% and 28.34%. Large normal differences identify a tail in the across-geometry contrast even with true materials. The cohorts overlap and also differ in geometry, visibility and reflectance. Their differences and the rank correlations do not isolate causes. No open-boundary effect can be estimated on this support. [Cohort definitions and full scores](summary.json) · [Additional paired diagnostics](paired-diagnostics.json).

## Comparison with original-light recovery

| Held-out endpoint | Gate 13 original-light RGB RMSE | Gate 14 rotated-light RGB RMSE vs. true Oracle |
| --- | ---: | ---: |
| K1-Oracle | .001062 | .003157 |
| K1-O1 | .002371 | .004456 |

Gate 13 compared an eight-draw native estimate against archived original-light targets. Gate 14 used one common independent evaluator for all four conditions under rotated L2. The table demonstrates the limits of the original-light fit as a predictor of unseen-light accuracy. It does not identify an error increment caused solely by changing the light. Within Gate 14, O1's recovered material reduced local RGB squared error relative to true O1 at 4,584 points, and relative to recovered Oracle at 7,457 points, always using true Oracle as the target. Across the full support, recovered O1 was 51.7% worse than true O1 in RGB RMSE. The fixed-true-material rendering discrepancy is an observed control, not an irreducible or attainable bound for inverse rendering. [Gate 13 original-light trajectories and estimator checks](../../publication_gate13/complete-v3/RESULTS.md).

## Numerical verification and artifacts

The offline verifier replayed and hash-checked 20 native captures and checked 12 analysis artifacts. All per-camera, per-condition diffuse/specular/RGB gates passed. The worst coarse-to-fine maximum absolute channel changes were .000321 diffuse, .000612 specular and .000931 total RGB (limit .003). The respective worst pooled relative L2 values were .000405, .000841 and .000442 (limit .002). None of the 19,516 observations needed refinement beyond 256²/512². The five contrast RGB root mean square coarse-to-fine changes ranged from 2.22e−6 to 2.47e−5, below 0.84% of the corresponding pooled RMSEs. Local cross-geometry coarse-to-fine contrast changes reached .00147 in one channel. These checks quantify resolution sensitivity. Absolute quadrature bias remains possible.

Native rendering and capture took 650.6 s on the frozen A100 runtime, with 4.61 GiB peak host RSS and 20.3 MiB peak CUDA allocation. The batch used 12,790,005,760 shadow directions, the same number of environment point-directions, and 25,580,011,520 BRDF point-directions. It used zero primary rays, native models, checkpoint loads and optimizer updates. Exit was zero, the owned container was absent and the complete batch occupied 28,585,783 bytes at verification. The raw and consolidated arrays remain in the hash-bound evidence directory. Figures use exposure 1 for RGB, a shared specular display divisor .03963, and a shared RGB RMSE display maximum .01131. Magenta marks undefined foreground. [Native receipt](native-receipt.json) · [Artifact manifest](artifact-manifest.json) · [Publication manifest](publication-manifest.json) · [Preserved v1 failure](../failure-v1/RESULTS.md).

## Next experiment

Prioritize **matched one-light versus two-light K1 recovery on oracle geometry**. Reuse the original Bell acquisition and the preselected rotated L2, match the fitting cameras, geometry, physical initialization, loss and total photometric updates/draws, and allocate the two-light arm's exposure across both known lights. Freeze the acquisition and observation split before training. Judge the comparison with held-camera Q, signed width errors and common-eligible orientation alongside RGB. If rotated L2 is used in fitting, report its held-camera score as view generalization and reserve a distinct predeclared illumination for any independent relighting claim. E.15 motivates testing continuous two-light information in a full-field estimator, while Gate 14 shows why fitting-light RGB alone is an insufficient endpoint. Keep the Chart/Ambient objective/representation comparison and D2 unknown-light recovery separate so that acquisition, representation and illumination estimation remain distinguishable. [Gate 13 findings and research backlog](../../../RESEARCH_BACKLOG_GATE14.md).
