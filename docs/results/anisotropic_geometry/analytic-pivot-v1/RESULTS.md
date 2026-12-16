# Analytic anisotropic pivot

**The first-order anchor was the stronger analytic candidate. Neither candidate met the predeclared geometry-signal criteria.** Both improved known-light descent versus the matched scalar anchor, triggering the bounded fitted-light comparison. They also improved ordinary fitted-light descent and RGB relative to that scalar control, but the gains were too small and both trailed the archived physical-integral controls. Defer native integration and a geometry pilot. [Frozen criteria](../../../protocols/SPHERE_ANALYTIC_PIVOT_V1.json) · [Execution manifest](artifact-manifest.json)

## Fixed encoders and teacher replay

The first-order encoder uses the preserved scalar and physical differential tables, including the Fresnel mass response, with no learned coefficients. The covariance variant adds a bounded quadratic rotation-Hessian term. It transports the **trace-free** slope covariance through the mirror-direction derivative, contracts it with the tangent rotation generators in each SH band, and applies that operator twice to the scalar moments. Thus the remainder is quadratic at isotropy and survives omitting the constant and linear parts. The fixed band damping limits its norm without introducing an eigenframe choice. The test measured no change in scalar values or first-order anisotropic derivatives, with a nonzero higher-order response of .01156 on the finite perturbation witness. Gauge and precision checks passed, and the output stayed at 144 features.

| Held P95 relative error | Matched scalar | First order | Covariance | V2 | V4 first-order fit | Frozen limit |
|---|---:|---:|---:|---:|---:|---:|
| Conditional features | .720 | .700 | .699 | .219 | .261 | .08 |
| Conditional normal Jacobian | .946 | .934 | .935 | .404 | .481 | .20 |
| Conditional tensor Jacobian | 1.010 | 1.000 | 1.026 | .813 | .823 | .20 |
| Energy-weighted features | .799 | .776 | .776 | .178 | .214 | Diagnostic |
| Energy-weighted normal Jacobian | .988 | .976 | .977 | .397 | .442 | Diagnostic |
| Energy-weighted tensor Jacobian | 1.126 | 1.089 | 1.106 | .692 | .675 | Diagnostic |
| Mass | .388 | .335 | .335 | .027 | .047 | .02 |
| Mass Jacobian | .592 | .408 | .408 | .098 | .118 | .12 |

| Remaining inherited check | Limit | First order | Covariance |
|---|---:|---:|---:|
| Held feature maximum | .30 | .857 | .860 |
| Stress feature maximum | .40 | .847 | .846 |
| Stress normal P95 | .35 | .971 | .971 |
| Stress tensor P95 | .35 | .995 | 1.053 |
| Historical grazing normal errors | .35 each | .930 / .00342 | .932 / .0414 |
| FP32 versus FP64 normal P95 | .035 | Pass | Pass |
| FP64 gauge maximum | 1e-10 | Pass | Pass |
| CPU appearance relative to G | 4× | .731× | .821× |

The archived teacher order checks for normal, tensor and mass were .003865, .005281 and 7.70e-6 against .12, .12 and .01. Normal step disagreement was 7.18e-5 against .04. Both analytic encoders passed these unchanged inherited checks and failed ten of 17 overall physical gates. The geometry test evaluates them as approximate encodings, with exact conditional integration remaining a separate goal.

First order gave normal-1, normal-2, trace, diagonal and shear P95 of .960, .755, .918, 1.228 and .984. Corresponding energy-weighted P95 was .983, .871, .983, 1.250 and .992. Its near-isotropic tensor P95 was .132, versus .843 for scalar and 1.298 with covariance. Exact isotropy still has the same first derivative for both anisotropic candidates. The quadratic covariance correction can develop steep derivatives nearby even as it vanishes quadratically at the origin. First-order normal P95 was .983 near the pole, .915 at grazing, .649 for narrow widths and .983 at high ratio. Thus good behavior near isotropy does not establish useful broad-domain teacher accuracy. [Per-axis, difficult-region, and independent teacher comparisons](direct.json)

On the shared known-light linearized targets, scalar gave 342/512 wrong-or-flat ordinary descents. Both anisotropic candidates gave 289/512, an improvement of 53, and all three gave 6/16 stress failures. The threshold was 16 fewer ordinary failures with no stress regression, or two fewer stress failures within the ordinary regression limit. Both anisotropic candidates passed on ordinary support. Forward plus backward CPU medians at 512 points were 41.35, 43.00 and 47.74 ms for scalar, first order and covariance. The covariance term added about 11% over first order. The scalar timing retains the unused differential table lookup so it measures the shared fixture as implemented.

## Fitted-light geometry-gradient transfer

Fit 18 C-style illumination decoders over three Gate 27 lights, two seeds and three encodings using the original 2,880 fitting records, 1,000 Adam steps and batch size 16. The three new arms had paired initial states and sampling tapes within each light/seed. The archived A/B/C/D runs used the original numerical runtime. Archived A's tape matched the fresh runs, while its initializer fingerprint differed. Treat comparisons with A/B/C/D as archived references with that qualification. The fresh arm comparisons are matched.

Use the exact same 144 saved held cases, stencil support, oracle reflectance energy and exact diffuse record for the three new arms. Archived A/B/C share the oracle-energy setup. D integrates its learned directional predictions against the kernel and serves as a separate oracle-style control. No new teacher radiance or geometry queries were used.

| Encoder | Wrong total descents / 1,728 | Wrong specular descents / 1,728 | Held linear RGB RMSE |
|---|---:|---:|---:|
| Matched scalar | 496 | 548 | .005976 |
| First order | **445** | **466** | **.005119** |
| Covariance | 457 | 514 | .005439 |
| Archived radial A | 569 | 562 | .005861 |
| Archived degree-two B | 571 | 570 | .005903 |
| Archived physical-integral C | 275 | 304 | .002575 |
| Archived directional-integral D | 272 | 315 | .002424 |

All 1,728 eligible off-center stencils resolved in each pooled comparison. First order improved on its scalar control by **2.95 percentage points total and 4.75 specular**, short of five on both. Its improvements versus radial A were 7.18 and 5.56 points. Covariance improved on scalar by 2.26 and 1.97 points and on A by 6.48 and 2.78. First-order total/specular error rates exceeded C's by 7.99/9.03 points on L0, 7.64/4.69 on L1 and 13.89/14.41 on L2. Both analytic variants failed the per-light noninferiority requirement of five points against C. Both met the RGB requirement. [Pooled and per-light comparisons](gate27-summary.json)

A restricted nuisance check profiled a shared illumination gain on the saved L2 multiview groups. All four eligible group/seed cases were defined for every arm and had concordant directions. This small comparison cannot distinguish the encoders and covers gain alone. A joint width/gain profile would need new material-perturbed reference arrays and was outside this batch.

![Analytic teacher errors and fitted-light geometry signal](analytic-comparison.svg)

## Decision

Retain the first-order anchor as useful local evidence and stop the covariance remainder here. It costs more and gives worse fitted-light descent than first order on both total and specular. Neither analytic candidate justifies native integration or a short geometry pilot under the predeclared criteria.

Reassess simpler tensor-aware appearance using existing Gate 24/25 and Gate 27 evidence. Prefer a small matched, bounded degree-two tensor correction with a scalar counterpart and evaluate under physically informative lights. Gate 27 B's result, especially under the degree-two-canceling L1 lighting, gives no basis for assuming that a degree-two correction will help. Require a demonstrable direction signal before approving geometry. Preserve the physical-integral controls, scalar and first-order anchors, 144-feature research record, and untouched final reservation.

The batch finished in **83.31 seconds** on four CPU cores. It used 288,000 decoder-record evaluations and no teacher directions. The worker exit code was zero. No moment fitting, GPU execution, full geometry training or final-admission evaluation ran.
