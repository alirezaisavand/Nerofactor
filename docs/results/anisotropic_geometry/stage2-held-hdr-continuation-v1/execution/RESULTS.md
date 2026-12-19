# Sphere held-only Stage-II continuation

Frozen host exit code 0. Both original trained models remain immutable.

Native status complete after 1207.63 s. Actual direction slots 11,352,932,352; light slots 31,564,234,752; Oracle primary rays 10,240; receiving material predictor points 5,602.

## Numerical witnesses

| Witness | Pixel | Aligned height | Cross max absolute | Cross max relative L2 | Passed |
|---|---:|---:|---:|---:|---|
| N-A-recovered | 28218 | 4096 | 0.0001890328 | 0.0003339508 | True |
| T-A-recovered | 28218 | 4096 | 0.0002448739 | 0.0002468917 | True |
| oracle-failed | 28218 | 4096 | 0.0001569696 | 0.0002414952 | True |
| oracle-grazing | 18716 | 4096 | 5.18413e-06 | 0.0003047207 | True |

The complete independent held evaluation and file-only verification passed. See the [scientific report](REPORT.md), [numerical summary](summary.json), [supplemental analysis](supplemental.json) and comparison figures.

## Scientific conclusion

**The geometry contribution transfers to transport accuracy and orientation recovery. Overall material recovery and novel-light performance remain mixed.** The original independent held comparison is now complete, with all numerical gates passed. The largest absolute difference over all nested comparison gates is .00299475 (limit .003), and the largest relative L2 difference is .00198376 (limit .002). These are convergence diagnostics. The more stringent independent aligned witnesses all pass, with maximum cross-rule absolute error .00024487 and relative L2 .00033395. The native run took 20.13 minutes and consumed 11.35 billion direction slots (47.3% of the 24-billion ceiling). It performed no optimizer updates or checkpoint reads.

The ten 32×32 panels contain 10,240 lattice observations. The Oracle and Cycles foreground each contain 2,800 observations. N-A has 2,802 admitted receiving observations including two excess observations, of which 2,789 have defined fixed correspondence. T-A has 2,800 receiving observations, all with defined fixed correspondence. Neither misses a foreground observation on this lattice. The common qualified comparison includes 2,789 observations, with all orientation eligible. These counts describe the sparse held panels; the previously admitted full-raster receiving inventories retain their own denominators.

| Metric, common qualified support | N-A | T-A | Relative T-A change |
|---|---:|---:|---:|
| Signed normal p95 (degrees) | 3.424 | 1.892 | -44.7% |
| Position displacement p95 | .00273 | .00104 | -62% |
| Director orientation p95 (degrees) | 1.831 | .759 | -58.5% |
| Transported tensor Q p99 | .62714 | .60224 | -4.0% |
| Fixed material original-HDR RGB RMSE | .01140 | .00832 | -27.0% |
| Fixed material rotated-HDR RGB RMSE | .00868 | .00699 | -19.4% |
| Recovered material original-HDR RGB RMSE | .03539 | .03511 | -0.8% |
| Recovered material rotated-HDR RGB RMSE | .03209 | .03400 | +5.9% |
| Estimated-light RGB RMSE versus full Cycles scene | .06582 | .05697 | -13.4% |

The matched fixed-material controls isolate the receiving geometry and its visibility under the shared Beckmann surrogate and HDR lighting. Their improvements support the geometric transport benefit of T-A. The lower hemisphere contains 714 common observations, where normal p95 falls from 4.125° to 1.897° and displacement p95 from .003814 to .001139. Physical Q remains dominated by the width discrepancy (median .60005 and .60003). The recovered material improves original-HDR and rotated-HDR RGB in only five of ten cameras each, and the pooled rotated-HDR error increases. Thus the geometric improvement does not establish a consistent overall advantage in recovered material relighting. The full Cycles scene includes the finite-radius point emitter, MULTI_GGX and indirect transport; its separate cross-model discrepancy must retain that qualification.

### Shared material and illumination limitations

The authored GGX widths are .79057/.07906, with ratio 10. In both recovered Beckmann fields, nearly every major width is at the upper bound and most minor widths are close to the lower bound. Descriptive near-bound counts are given below for the full common support. The cutoffs are numerical descriptions of saturation and do not alter evaluation selection.

| Saturation diagnostic | N-A | T-A |
|---|---:|---:|
| Major within 1e-5 of 1 | 2789/2789 | 2787/2789 |
| Minor ≤ .041 | 1734/2789 | 2273/2789 |
| Width ratio ≥20 | 2576/2789 | 2594/2789 |
| Median width ratio | 24.51 | 24.87 |
| Mean metallicity | .80935 | .78636 |

Both colors saturate near pure red, while the original authored base color includes a nonzero blue contribution. The major/minor parameter comparison is qualified by the different GGX and Beckmann lobe shapes. Saturation and the poor recovered light shape remain important even with that qualification. Gain-aligned HDR relative L2 is .98712/.98646, and the squared light-substitution residual dwarfs the material and geometry squared residual terms under the common HDR-only controls. The resulting ambiguity may involve the finite emitter, BRDF mismatch, indirect transport, directional light capacity and the joint objective. The evidence does not identify the individual cause.

Under independent original-HDR relighting, T-A lowers the recovered specular RMSE but raises diffuse RMSE. Under rotated HDR the diffuse error increases substantially and specular error increases slightly. The recovered rotated-HDR diffuse/specular cross terms are +.12618 and -.01952, small compared with the component squared residual sums. This qualifies the stronger negative coupling seen in the earlier native validation comparison against Cycles. The improved estimated-light held reconstruction cannot by itself establish diffuse–specular disentanglement or novel-light generalization.

The primary research opportunity is reducing width saturation and material–illumination ambiguity under a physically compatible, calibrated evaluation design. Preserve both current material histories and the V2 geometry representation. Future causal experiments should separate BRDF/source-model mismatch from jointly learned-light ambiguity and regularization. No new training is authorized by this execution. The current evidence supports the geometry contribution, with limited downstream gains and a negative pooled novel-light material outcome under this recipe.
