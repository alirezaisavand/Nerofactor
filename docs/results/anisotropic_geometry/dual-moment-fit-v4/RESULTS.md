# V4 covariant conditioning and physical anisotropic initialization

**Both matched CPU fits completed. Neither passed development.** Gram conditioning improved the basis singular-value ratios but worsened ordinary held derivatives. The physical first-order anchor repaired the exact-isotropic differential and improved nearby tensor derivatives, while broad anisotropic error and held normal descent remained inadequate. Keep V2 as the strongest ordinary-development control. The 512 final-admission cells stayed unopened. [Execution manifest](artifact-manifest.json)

## Interventions and execution

Both candidates used width 128, the fixed V3 32/32 original/supplemental minibatch mix, the same seed, Adam schedule and 30,000 updates. They reused the authenticated V1 and V3 targets, V2 scalar anchor, physical kernel and 144-feature layout. The Gram run made no new teacher queries.

For each spin slot the first candidate applies √(tr G/2 + λ²) times the inverse square root of G + λ²I to the real/imaginary residual, where G is the 2×2 basis Gram matrix and λ = .20. The positive ridge gives a smooth, eigendecomposition-free action and preserves first-order response at zero residual basis. The CPU check gave a rank-degeneracy AD/finite-difference maximum discrepancy of 6.99e-11 and an isotropic shear derivative discrepancy of 2.78e-17 relative to the unconditioned map with identical weights. The median second-to-first singular ratio on 16,208 usable positive-order development slots rose from .440 to .949. On 124 slots from four high-ratio polar states it rose from .406 to .640, while the fraction below 1e-3 stayed at 24.2%. The ridge preserves stability and leaves nearly absent directions weak. [Focused Gram checks](gram-cpu-checks.json)

The Gram run failed development and its exact-isotropic training tensor P95 remained 2.442. That triggered the second candidate. Its 65×65 table differentiates the physical Gaussian slope density at fixed support through the diagonal and shear scores, including the normalization terms for moments and the Fresnel masses. It expresses the two responses in spin orders m−2 and m+2 and uses two shrinking polar probes for the leading terms. The analytic correction tapers away from isotropy, and the conditioned learned residual has zero first derivative at isotropy. Changing learned weights preserved the scalar values and the first-order physical differential bit for bit in the fixture. On 320 saved exact-isotropic V3 states, table validation gave trace-free feature Jacobian P95 **1.37e-4** and mass-Jacobian P95 **2.40e-5**. The table used 40,135,680 direction slots plus 18,432 for the two-state smoke check. [Conditional decision](first-order-decision.json) · [Anchor receipt](first-order-anchor-receipt.json)

All three phase exits were zero. The Gram fit, anchor preparation and first-order fit took 452.83 s, 42.75 s and 478.78 s, respectively. Total elapsed time including checks and the decision was **17 min 4 s**. Both fits used four CPU cores with a 24 GiB address-space limit. The 512-point CPU appearance fixture took 43.66 ms for archived V2, 43.85 ms for V3 width 128, 46.43 ms for Gram, and 50.71 ms for first order. The V4 variants were about 5.9% and 15.6% slower than V3 in this fixture, at 1.180×/1.291× their matched N and .802×/.877× their matched G. The combined native GPU cost is unmeasured.

In the matched V3/V4 objective, the final 21 logged mixed-loss records had median .0512 for V3 width 128, .0857 for Gram and .0746 for first order. The original/supplement medians were .0710/.0263, .0903/.0761 and .0792/.0645. The two V4 histories improved across the schedule, with late mixed loss above V3 on the same sampling mix. A single fixed budget cannot separate function conditioning from remaining optimization difficulty.

![Matched fitting trajectories and high-band normal derivatives](fit-and-bands.svg)

## Development results

| Ordinary held P95 relative error | V2 | V3 width 128 | V4 Gram | V4 first order | Limit |
|---|---:|---:|---:|---:|---:|
| Conditional features | .219 | .248 | .263 | .261 | .08 |
| Conditional normal Jacobian | .404 | .469 | .497 | .481 | .20 |
| Conditional tensor Jacobian | .813 | .759 | .869 | .823 | .20 |
| Energy-weighted features | .178 | .209 | .208 | .214 | Diagnostic |
| Energy-weighted normal Jacobian | .397 | .433 | .443 | .442 | Diagnostic |
| Energy-weighted tensor Jacobian | .692 | .637 | .690 | .675 | Diagnostic |
| Mass | .0272 | .0357 | .0402 | .0475 | .02 |
| Mass Jacobian | .0983 | .1005 | .0954 | .1184 | .12 |

| Remaining check | Limit | Gram | First order |
|---|---:|---:|---:|
| Held conditional feature maximum | .30 | .623 | .512 |
| Stress feature maximum | .40 | .448 | .450 |
| Stress normal Jacobian P95 | .35 | .676 | .641 |
| Stress tensor Jacobian P95 | .35 | 1.027 | .835 |
| Historical grazing normal, each | .35 | .476 / .0102 | .465 / .00342 |
| FP32 normal P95 | .035 | 4.68e-6 | 4.61e-6 |
| Gauge maximum | 1e-10 | 1.25e-15 | 1.22e-15 |
| CPU relative to G | 4× | .802× | .877× |

The four inherited independent teacher checks passed in both receipts. Normal, tensor and mass order P95 were .003865, .005281 and 7.70e-6 against .12, .12 and .01. Normal step agreement was 7.18e-5 against .04. Each V4 fit failed nine of 17 checks. On the separate 32-state audit, normal/tensor P95 against order 64 were .589/.890 for Gram and .565/.816 for first order. [Gram receipt](gram-receipt.json) · [First-order receipt](first-order-receipt.json)

On the shared linearized known-light target, wrong or flat ordinary descents were **163/512 for V2, 189/512 for V3 width 128, 200/512 for Gram, and 184/512 for first order**. Stress counts were **6/16, 3/16, 5/16 and 5/16**. All reference descents were defined. Ordinary RGB RMSE was .001907, .002386, .002468 and .002869, respectively. These are direct known-light gradient probes with the same target, outside the learned-decoder and volume-rendering path.

### Derivatives and difficult regions

| Held conditional per-axis P95 | V2 | V3 width 128 | Gram | First order |
|---|---:|---:|---:|---:|
| Normal 1 | .403 | .468 | .506 | .477 |
| Normal 2 | .443 | .528 | .551 | .554 |
| Trace | .593 | .575 | .600 | .586 |
| Trace-free diagonal | .838 | .793 | .848 | .828 |
| Trace-free shear | .921 | .843 | 1.148 | .971 |

First order cut tensor P95 to **.432** on 66 near-isotropic ordinary states, versus .934 for V2 and .791 for V3 width 128. On exact-isotropic supervised states, total tensor P95 was .00133 versus 2.442 for Gram. In the independent width-.5 exact-pole control, first-order normal and tensor errors were 3.16e-5 and 5.66e-5, versus .0203 and .287 for Gram. On the narrowest ordinary cohort, tensor P95 declined from 1.235 for V3 width 128 to .930. On the high-ratio cohort it remained .955, and grazing normal P95 was .445 versus V2's .374. The first-order physical derivative thus fixes the initialization region without solving strongly anisotropic response.

At degrees 1, 2, 4, 8 and 16, first-order normal P95 was .163, .149, .232, .465 and 1.099. Degree 16 still accounted for 78.5% of ordinary squared normal error. The corresponding Gram values were .170, .145, .214, .503 and 1.167. The full comparison includes energy-weighted per-axis tables. [Cohorts, axes and bands](comparisons.json)

![Development normal and tensor cohorts](development-cohorts.svg)

## Decision

Defer independent final admission, native integration and geometry-gradient transfer. The V4 runs distinguish two issues. Conditioning the coefficient basis alone did not improve learned derivatives. Anchoring the first-order physical response solved exact-isotropic initialization, but the learned higher-order anisotropic residual still misses broad geometry-driving gradients. The evidence does not support another width or data sweep.

The concrete next pivot is a **fixed reflected-covariance encoding**. Push the Beckmann slope covariance through the reflection Jacobian at the mirror direction, and use its tangential trace-free part in a band-damped analytic spherical-harmonic Hessian correction. Retain the scalar and verified first-order anchors and subtract the value and first-order part of the analytic correction at isotropy so only its higher-order contribution is added. Keep the 144 outputs and require a small file-only comparison against the existing teacher and V2 on the difficult regions, including sign fidelity and cost, before considering any native implementation. The local reflection approximation may fail at grazing and high aspect ratio, so those cases should be decisive. No further fit, GPU execution, geometry training or labeled final-admission evaluation was performed.
