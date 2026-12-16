# First physical dual-moment fit · complete and below accuracy requirements

The authorized CPU run completed all 3,000 updates and all 262,029,312 teacher direction slots. Exit code was 0. **The fitted map failed the scientific admission criteria.** Seven of 17 checks passed, including teacher convergence, precision, tangent gauge and CPU runtime. All ten approximation accuracy checks failed. Keep the 144-feature architecture and the captured teacher. Defer native integration and I-A/T-A geometry training. [Frozen protocol](../../../protocols/SPHERE_DUAL_MOMENT_FIT_V1.md) · [Receipt](receipt.json) · [Artifact manifest](artifact-manifest.json)

## Training and cost

The logged minibatch objective fell from 88.891 at update 1 to 2.572 at update 101 and .2845 at update 3,000. The last five records had median .2845, with the lowest logged value .2587 at update 2,801. The late improvement establishes further progress in the fitting objective. The sparse, stochastic record cannot establish convergence, and the 3,000-update endpoint remains the only decision point. [Loss ledger](fit.jsonl)

![Logged value and derivative loss at fixed update boundaries](fit-trajectory.svg)

| Phase | Wall time | Teacher slots |
|---|---:|---:|
| FP64 training teacher, 8,192 states | 86.41 s | 167,772,160 |
| One fit, 3,000 updates × 64 states | 53.56 s | 0 |
| 512 held states, 16 stress states, 32-state finer audit | 140.52 s | 94,257,152 |
| 512-point CPU benchmark and receipt | .93 s | 0 |
| **Total** | **281.42 s** | **262,029,312** |

Four CPU cores were assigned. Peak process RSS was 7.46 GiB. Verified output size was 38,267,216 bytes. At 512 points, median forward plus backward took **39.58 ms for original N, 58.37 ms for project G and 40.29 ms for the fitted path**, or **1.018× N and .690× G**. The frozen CPU ceiling was 4× G. This fixture measures the appearance path and does not establish native GPU step cost.

## Frozen accuracy results

Relative errors use the original per-quantity floors. The ordinary held partition has 512 states. The stress panel has 16. The independent audit contains all 16 stress states and 16 spread across the held inventory.

| Approximation criterion | Limit | Measured | Result |
|---|---:|---:|---|
| Held moment features P95 | .08 | .4643 | Fail |
| Held moment features maximum | .30 | .8570 | Fail |
| Held normal Jacobian P95 | .20 | .7790 | Fail |
| Held tensor Jacobian P95 | .20 | .9090 | Fail |
| Held mass P95 | .02 | .1703 | Fail |
| Held mass Jacobian P95 | .12 | .3417 | Fail |
| Stress feature maximum | .40 | .8256 | Fail |
| Stress normal Jacobian P95 | .35 | .8923 | Fail |
| Stress tensor Jacobian P95 | .35 | 1.0443 | Fail |
| Historical grazing normal Jacobian, each | .35 | .5401 / .3217 | Fail / pass |
| FP32 versus FP64 normal Jacobian P95 | .035 | 1.31e-6 | Pass |
| FP64 tangent-gauge maximum | 1e-10 | 9.63e-16 | Pass |
| Appearance fixture relative to G | 4.00 | .690 | Pass |

Held medians were .2046 for conditional moments, .4121 for the normal Jacobian, .5335 for the tensor Jacobian, .03568 for masses and .1343 for mass Jacobians. The unnormalized moment P95 was .3447. Holding the physical tensor fixed in the moving tangent frame gave a normal-Jacobian P95 of .7788, very close to .7790 for fixed ambient logits. The failure persists under both normal-motion definitions.

### Independent teacher convergence

| Teacher comparison | P95 limit | P95 | Maximum |
|---|---:|---:|---:|
| Order-48 radial versus independent order-64 normal Jacobian | .12 | .003865 | .05820 |
| Order-48 radial versus independent order-64 tensor Jacobian | .12 | .005281 | .06411 |
| Order-48 radial versus independent order-64 mass | .01 | 7.70e-6 | 1.61e-5 |
| Independent normal Jacobian, full versus half step | .04 | 7.18e-5 | .001363 |

Order-48 versus order-64 feature P95 was .000694. Learned versus independent order-64 P95 was .794 for features, .873 for normals and .995 for tensors on those same 32 rows. The teacher gap is much smaller than the approximation error. The two grazing witnesses at 89.3° and 88.5° from the normal had teacher normal discrepancies of .00028 and .00032. Their corresponding learned discrepancies were .5401 and .3217. The isolated pass at 88.5° occurred on the near-isotropic width pair .98/.99. [Full statistics and precision witnesses](accuracy.json)

## Where the fit fails

![Held feature, normal and tensor errors by incidence angle, width and aspect ratio](held-error-cohorts.svg)

The conspicuous problem extends beyond grazing. Held moment P95 was .733 at 0–30° from the normal (47 states) and .365 at 85–90° (144 states). The corresponding normal-Jacobian P95 was .873 and .569. For geometric mean width below .10 (50 states) the tensor-Jacobian P95 was 1.548. At width .40–.70 (116 states), tensor P95 was .745 and normal P95 was .812. At major/minor ratio below 1.10 (66 states), feature and normal P95 were .413 and .771. Ratios of 8 or greater (35 states) gave .597 and .842.

At exact isotropy and polar incidence with width .5, independent-reference feature and normal-Jacobian errors were .783 and .465. At the same width and 78° they were .161 and .350. At width .041 and the pole, the fitted fifth-power mass was .02070 compared with a radial teacher mass of 4.78e-14, while the zeroth mass was 1.0155 versus .9975. The fifth-power term is nearly suppressed in this limit, and the fit assigned it substantial energy.

Degrees 8 and 16 accounted for 73.9% of held squared conditional moment error and 94.3% of held squared normal-Jacobian error. The Schlick fifth-power block contributed 68.9% of the conditional moment error energy and 62.6% of the normal-Jacobian error energy. After restoring the two masses, the zeroth block contributed 96.0% of the squared unnormalized moment error. A repair confined to the fifth-power block would therefore leave the dominant unnormalized discrepancy. These are error-energy shares over the captured held states, not an ablation of the training objective. All cohort counts and both sets of stress metrics are preserved. [Cohort distributions](cohorts.json) · [Per-state arrays](error-distributions.csv)

![Learned and teacher normal errors on the fine independent stress inventory](independent-stress.svg)

Under the frozen band-limited light, held RGB RMSE was .01160 and 184/512 normal-descents were wrong or flat (35.9%). Stress RMSE was .01522 and 9/16 descents were wrong or flat (56.3%). All reference descents were defined. The relative normal-loss-gradient median and P95 on the held panel were 10.77 and 115.10. Those ratios include small reference gradients around the prescribed slight target displacement, so the sign counts offer a separate directional check. This was direct known-light kernel evaluation. Decoder fitting, nuisance tradeoffs and volumetric geometry updates were outside the batch.

## Research decision

The dominant measured problem is learned reproduction of the high-band angular response and its derivatives, including the scalar limit. FP32 precision, tangent gauge, the teacher and CPU cost all passed. This one run cannot separate limited optimization progress from difficulty learning the function directly from raw coefficients.

The smallest next intervention is a **single scalar-anchored residual fit** within the same 144 features. Supply a smooth isotropic physical anchor over outgoing cosine and mean squared width for both moment blocks and their masses, with explicit coverage at polar incidence. Reuse the accepted teacher and fit the tensor-dependent residual. Preserve terms linear in the spin-two deviator so the anisotropic gradient can open at isotropy. In particular, anchor the Schlick mass ratio in a coordinate with usable near-zero dynamic range. Keep the existing held test and 3,000-update budget for one prospective comparison. Require the anchor itself to match its scalar reference and report the incremental evaluation cost before considering native integration. The current fit gives no reason to raise quadrature order, vary feature dimensionality, repeat a baseline, or start a geometry history.

The seed-6033 global screen remains inconclusive, and seed 6034 remains incomplete. No second fit or geometry experiment was launched.
