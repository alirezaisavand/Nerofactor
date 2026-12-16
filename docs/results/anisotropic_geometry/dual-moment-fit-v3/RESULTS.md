# V3 derivative coverage and hidden width

**Both CPU candidates completed and missed the frozen development thresholds.** Width 128 improved on width 64 in several targeted metrics, but V2 still has the better ordinary-development normal Jacobians and descent fidelity. Keep native integration and independent admission deferred. The 512 reserved cells remained untouched. [Execution manifest](artifact-manifest.json)

## Matched design and execution

The teacher supplied 2,048 new states. These comprised 768 near-polar high-ratio, 640 narrow, 320 near-isotropic and 320 exact-isotropic states. All came from the original fitting-cell partition, excluded all ordinary development and final-admission cells, and received both normal and all three tensor derivative directions. Order-48 integration used 207,618,048 direction slots. Each 30k fit drew 32 original and 32 supplemental states per update, with the fixed V2 optimizer and schedule. The original targets, scalar anchor, physical kernel and 144 outputs stayed fixed. Width 64's training probe supported the width-128 test because derivative errors were still large on the supervised states themselves. [Width decision](width128-decision.json)

Teacher generation took 165.3 s. The width-64 and width-128 fits, including scoring, took 380.7 s and 397.4 s. Total elapsed time including the inter-arm decision was about 16 min 7 s. All three exit codes were zero. Four CPU cores and a 24 GiB address-space limit applied. At 512 points, width 64 took 43.67 ms forward plus backward, versus 39.11 ms for original N and 58.07 ms for G. Width 128 took 43.85 ms, versus 39.05 ms and 58.13 ms. These CPU fixture timings do not establish native cost.

The last 21 logged mixed losses had medians .0655 and .0512 for widths 64 and 128. The original and supplemental portions were .0843/.0389 and .0710/.0263. The logged objectives improved through the schedule. They do not establish convergence, and V1/V2 used different objectives or sample mixes.

![Fitting trajectories and held high-band normal error](fit-and-bands.svg)

## Development comparisons

| Ordinary development P95 | V1 | V2 | V3 width 64 | V3 width 128 | Limit |
|---|---:|---:|---:|---:|---:|
| Conditional features | .464 | .219 | .257 | .248 | .08 |
| Conditional normal Jacobian | .779 | .404 | .472 | .469 | .20 |
| Conditional tensor Jacobian | .909 | .813 | .854 | .759 | .20 |
| Mass | .170 | .027 | .048 | .036 | .02 |
| Mass Jacobian | .342 | .098 | .128 | .101 | .12 |
| Energy-weighted features | .345 | .178 | .202 | .209 | Diagnostic |
| Energy-weighted normal Jacobian | .566 | .397 | .463 | .433 | Diagnostic |
| Energy-weighted tensor Jacobian | .829 | .692 | .671 | .637 | Diagnostic |

| Remaining check | Limit | Width 64 | Width 128 |
|---|---:|---:|---:|
| Held feature maximum | .30 | .573 | .485 |
| Stress feature maximum | .40 | .440 | .442 |
| Stress normal Jacobian P95 | .35 | .773 | .658 |
| Stress tensor Jacobian P95 | .35 | .867 | .848 |
| Historical grazing normal, each | .35 | .479 / .00896 | .459 / .00893 |
| FP32 normal P95 | .035 | 4.66e-6 | 4.87e-6 |
| Gauge maximum | 1e-10 | 1.73e-15 | 1.46e-15 |
| CPU relative to G | 4× | .752× | .754× |

The remaining four inherited teacher checks passed for both candidates. Normal, tensor and mass order comparisons were .003865, .005281 and 7.70e-6, against .12, .12 and .01. The normal step comparison was 7.18e-5 against .04. These values come from the unchanged independent V1 quadrature audit. Width 64 failed ten gates and width 128 failed nine. [Width-64 receipt](width64-receipt.json) · [Width-128 receipt](width128-receipt.json)

Using the same linearized known-light target, wrong or flat ordinary descents were 184/512, 163/512, 197/512 and 189/512 for V1, V2, width 64 and width 128. On stress states the counts were 9/16, 6/16, 4/16 and 3/16. All descents were defined. Ordinary RGB RMSE was .01160, .001907, .003288 and .002386. Stress RGB RMSE was .01522, .003368, .003056 and .002925. The stress improvement did not transfer to ordinary descent. The target is a shared linearization because V1's exact displaced target is absent from the saved captures.

### Axes, bands and difficult regions

| Ordinary conditional Jacobian P95 | V1 | V2 | Width 64 | Width 128 |
|---|---:|---:|---:|---:|
| Normal axis 1 | .757 | .403 | .476 | .468 |
| Normal axis 2 | .829 | .443 | .522 | .528 |
| Trace | .861 | .593 | .599 | .575 |
| Trace-free diagonal | .927 | .838 | .850 | .793 |
| Trace-free shear | .934 | .921 | .917 | .843 |

Width 128 lowered ordinary tensor P95 for geometric mean width below .10 from V2's 1.724 to 1.235, and for width ratios below 1.10 from .934 to .791. Near-polar ordinary tensor P95 instead rose from .899 to 1.039. At grazing incidences of at least 85°, normal P95 rose from .374 to .434. At width .5 and exact isotropy at the pole, the independent normal error was .0224 and tensor error .316 for width 128, versus .0308 and .434 for V2. The five scalar stress rows retained normal errors below .057, while tensor errors still ranged from .200 to .712.

Width 128's normal Jacobian P95 by degree 1, 2, 4, 8 and 16 was .141, .135, .184, .417 and 1.195. Degree 16 accounted for 79.5% of its squared normal error. Its stress normal P95 improved relative to V2, while stress energy-weighted normal P95 worsened from .669 to .918. [Per-axis, per-band and cohort tables](comparisons.json)

![Ordinary development cohorts for both Jacobian classes](development-cohorts.svg)

## Does the coefficient basis limit accuracy?

Width 128 reduced tensor P95 on the targeted training probes from 2.209 to 1.669 at exact isotropy, 1.595 to 1.333 near isotropy, 1.164 to .931 in narrow states, and .604 to .575 in polar high-ratio states. On the original training probe it changed .639 to .647. The wider network improved much of the targeted fit but left substantial errors on supervised samples, alongside the development failures.

A file-only local projection used the untrained covariant basis with independent coefficients for each saved state. It recovered teacher values on all 528 development states with relative P95 2.56e-16 after truncating singular values below the absolute or relative numerical cutoff. On the 320 exact-isotropic teacher states, projecting both trace-free tensor derivatives jointly into the first-order basis gave relative P95 8.99e-8. These projections establish pointwise expressiveness on those probes. They leave shared-coefficient learnability and arbitrary anisotropic Jacobians unresolved. Among the four development cases with width ratio above eight and incidence below 15°, 24.2% of positive-order slot matrices had a smallest-to-largest singular ratio below 1e-3, compared with .59% across the development inventory. This identifies ill-conditioned directions without showing they alone caused the failed fits.

**Next smallest test:** precondition the two real output directions of each covariant spin slot with a smooth ridge-regularized inverse square root of its 2×2 Gram matrix. The matrix rotates with the spin, so this can preserve gauge covariance and the exact scalar anchor. Keep the ridge finite at degeneracy so the first-order anisotropic response survives. Test that property, derivative accuracy and incremental cost before approving one matched fit on the existing targets. This is a more direct test of conditioning than another width increase or a new acquisition. No further fitting, GPU execution or reserved-set evaluation was performed.
