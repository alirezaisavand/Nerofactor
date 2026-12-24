# Sphere Stage-II identifiability V1 stopped at authored-material admission

The authorized batch stopped during the first reference phase, before the material perturbation checks, construction of fitting RGB targets, or any training. File-only replay authenticated the partial output, reproduced the quadrature and native compatibility statistics, and confirmed the precision failure. Host and native exit codes were 1 and the native container was removed. No retry was performed.

## Independent reference and native precision

All 24 authored points passed nested HDR quadrature convergence. On the grazing witness at camera 26, pixel 53816, the aligned 2048/4096 grids agreed to a maximum absolute component difference of 5.44e-9. The maximum aligned-grid versus nested estimate difference was 4.92e-6, with a largest component relative L2 of 2.06e-4. The authored pointwise D9 tensor reconstruction agreed with the chart covariance to 2.60e-8 against the 1e-6 threshold.

| Component | Native mean vs. reference relative L2 | Pooled empirical SE | Frozen SE limit | Channels beyond agreement bound | Precision |
|---|---:|---:|---:|---:|---|
| Diffuse | .04784 | .006749 | .010548 | 0 / 72 | Pass |
| Specular | .06627 | .029358 | .019421 | 0 / 72 | Fail |
| Total RGB | .05953 | .030590 | .021227 | 0 / 72 | Fail |

For total RGB, the pooled mean discrepancy was .037926 against the uncertainty-inclusive agreement limit .196750. The total RGB empirical SE was 44.1% over the precision limit. The 32 draws allow a noisy native mean under the existing agreement criterion, while their SE is too large to admit the measurement. The result does not establish agreement at the required precision, estimator bias, or a discrepancy in the deterministic reference.

Specular variance accounted for 92.1% of the pooled squared total RGB SE before including the diffuse term and covariance. The largest entry was red at camera 51, pixel 28184. Total RGB native mean was .34785 versus .31976 in the independent reference, with empirical SE .01643 and a signed difference of +.02809. Specular contributed +.02564 to that difference and .01611 SE. This channel accounted for 28.8% of the pooled squared total RGB SE. The saved directions and actual incident RGB for the watched row, plus per-draw diffuse and specular direction hashes for the full panel, remain in the original numeric capture.

[Precision figure](authored-precision.png) · [File-only replay and all 24 observations](precision-replay.json)

## Scope and scientific status

The native reference worker used 10.36 seconds and 4.98 GiB peak host RSS. File-only accounting reproduced 6,291,456 nested-mixture directions, 41,943,040 aligned-grid directions, and the same combined 48,234,496 light-direction slots. The 32 native calls used exactly 1,179,648 shadow slots. There were zero optimizer updates, zero checkpoint reads, zero held renders, and no fitted fields to compare. The factorial outcomes and the contributions of transport mismatch and learned illumination to width saturation remain unresolved. The previously accepted Sphere and Smoothcylinder results retain their original interpretation.

[Execution manifest and artifact identities](execution-manifest.json) · [Native stop](reference-console.txt)
