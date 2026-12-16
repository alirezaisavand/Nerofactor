# Scalar-anchored dual moments V2

**The frozen fit completed and improved on V1, but failed nine of 17 development checks.** The CPU worker returned 0 after 30,000 updates and zero new teacher directions. The 512 final-admission cells remain unlabeled and unscored. Keep the 144-feature design and defer native integration. [Receipt](receipt.json) · [Execution manifest](artifact-manifest.json)

## Accuracy on the shared development panel

Both maps are scored against the same 512 saved order-48 teacher states, using the frozen norm floors.

| Relative error | V1 median | V2 median | V1 P95 | V2 P95 | P95 limit |
|---|---:|---:|---:|---:|---:|
| Conditional features | .205 | .055 | .464 | .219 | .08 |
| Conditional normal Jacobian | .412 | .118 | .779 | .404 | .20 |
| Conditional tensor Jacobian | .534 | .322 | .909 | .813 | .20 |
| Energy-weighted features | .119 | .043 | .345 | .178 | Diagnostic |
| Energy-weighted normal Jacobian | .293 | .105 | .566 | .397 | Diagnostic |
| Energy-weighted tensor Jacobian | .379 | .254 | .829 | .692 | Diagnostic |
| Reflectance masses | .036 | .004 | .170 | .0272 | .02 |
| Mass Jacobian | .135 | .023 | .342 | .0983 | .12 |

V2 log-odds absolute P95 was .1005. The energy-weighted Jacobians include derivatives of both the masses and the conditional moments. V2 improved the typical errors for all eight quantities. The conditional tensor P95 improved only 11%, and its maximum increased from 1.774 to 2.502. [Full distributions and band statistics](comparisons.json) · [Per-state metrics](held-errors.csv)

| Remaining frozen check | Limit | V2 | Result |
|---|---:|---:|---|
| Held conditional feature maximum | .30 | .503 | Fail |
| Stress conditional feature maximum | .40 | .551 | Fail |
| Stress normal Jacobian P95 | .35 | .976 | Fail |
| Stress tensor Jacobian P95 | .35 | 1.000 | Fail |
| Historical grazing normal error, each against order 64 | .35 | .419 / .00891 | Fail / pass |
| Teacher order convergence, normal P95 | .12 | .003865 | Pass |
| Teacher order convergence, tensor P95 | .12 | .005281 | Pass |
| Teacher order convergence, mass P95 | .01 | 7.70e-6 | Pass |
| Independent normal step agreement P95 | .04 | 7.18e-5 | Pass |
| FP32 versus FP64 normal P95 | .035 | 4.61e-6 | Pass |
| FP64 gauge relative maximum | 1e-10 | 1.30e-15 | Pass |
| CPU appearance relative to project G | 4.00× | .750× | Pass |

The four teacher convergence rows reuse the authenticated V1 numerical evidence. Against the same 32-state order-64 audit, V2 improved feature P95 from .794 to .542 but worsened conditional normal P95 from .873 to .959 and tensor P95 from .995 to 1.030. The audit includes all 16 stress cases, so this regression reflects the tails. [Frozen development checks](development.json)

## Scalar limit, grazing and high bands

At exact isotropy and normal incidence with width .5, independent-reference conditional feature error fell from .783 to .0000108 and normal-Jacobian error from .465 to .0308. Across the five exact-scalar stress rows, V2 normal error ranged from .00335 to .0567. On the 66 held states with width ratio below 1.10, conditional normal P95 was .067. At the same time, tensor P95 was .934. The scalar anchor fixes value and normal behavior in this limit while leaving the learned response to emerging anisotropy inaccurate.

On the 47 held states below 30° incidence, normal P95 was .651. It was .374 on the 144 held states at 85° or above. The two historical grazing witnesses also diverged in behavior. The high-ratio .041/.99 witness at 89.3° still missed its normal limit (.419 versus V1 .540), while the .98/.99 witness at 88.5° improved from .322 to .00891. High-ratio polar stress cases remained near unit normal error. The archived fitting inventory contains only nine states within 5° of the pole and only one of those with width ratio above eight.

![Normal error across incidence, width and anisotropy](development-cohorts.svg)

Degree-16 normal P95 fell from 1.882 to .989 and still accounted for 79.4% of the remaining squared normal-Jacobian error. Tensor error was less isolated by band. In the log-SPD coordinates, the two trace-free directions contributed 84.7% of the held squared tensor-Jacobian error. The narrowest held cohort, at geometric mean width below .10, had tensor P95 of 1.724. Its energy-weighted tensor P95 was 2.021, so this is more than a conditional-moment normalization problem.

![Held feature and normal errors by harmonic degree](harmonic-errors.svg)

## Same-target descent and cost

Under the shared linearized displaced target, wrong or flat held normal descents fell from **184/512 to 163/512** (35.9% to 31.8%). Stress descents improved from **9/16 to 6/16**. Every reference descent was defined. Held RGB RMSE fell from .01160 to .001907, and relative loss-gradient P95 fell from 121.85 to 12.49. The large improvement in RGB and gradient magnitude yielded only a modest improvement in descent sign. This diagnostic uses the same target for both maps. The original exact displaced V1 test remains separately archived.

The V2 objective fell from 1.384 on the first update to .0787 at 30k. Logged minibatch medians were .3376 at 100–1k, .1026 at 10–12k, .0756 at 20–22k and .0637 at 28–30k. The loss continued to improve with a smaller learning rate. The run did not establish convergence, and the V2 objective includes terms absent in V1.

![V2 fitting objective and learning rate](training.svg)

Total wall time was **215.86 s** on four CPU cores, with the final update recorded at 213.97 s, peak process RSS **.815 GiB**, and 4,134,138 bytes of worker artifacts. At 512 points, median forward plus backward took **43.66 ms** for V2, **39.33 ms** for original N, and **58.18 ms** for project G. This is **1.110× N** and **.750× G** in the same CPU fixture. Native GPU cost remains unmeasured.

## Research decision

Keep native integration and independent final admission deferred. The dominant remaining defect is accuracy of the learned anisotropic differential. The near-polar, high-aspect-ratio normal tail coincides with very sparse physical coverage, while the larger tensor error also affects narrow near-isotropic states. The teacher and gauge evidence separate these failures from quadrature or coordinate instability. Sparse coverage is a plausible mechanism, not a demonstrated cause.

The smallest next test is a targeted supplement of physical derivative labels in those two regions. Keep the scalar anchor, architecture, schedule and update budget fixed. Assign every tensor axis on the supplemental states to address the poorly recovered trace-free response, and preserve the current V2 development criteria and unopened final cells. That tests coverage directly before increasing capacity or simply extending optimization. No additional fit, teacher acquisition, GPU work or geometry run was launched.
