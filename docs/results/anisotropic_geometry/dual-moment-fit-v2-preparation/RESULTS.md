# Scalar-anchored dual moments · CPU preparation

No fitting or geometry optimization ran. The V2 implementation keeps the 144-feature physical layout, improves the spin and mass coordinates, and exactly reproduces the prepared scalar anchor when the tensor is isotropic. A change to learned weights left the scalar output bit-identical and changed the first-order shear response at both oblique and polar incidence. [CPU checks](cpu-checks.json) · [Frozen fitting proposal](../../../protocols/SPHERE_DUAL_MOMENT_FIT_V2.md)

## Anchor accuracy and numerical behavior

The 65×65 scalar grid used order-48 integration. The sealed table reuses those 4,225 nodes and adds 130 near-polar physical evaluations to resolve the order-one derivative limit. Against independent order-64 references on 70 off-grid and boundary development states, the relative P95 errors were .0195 for conditional features, .000381 for energy-weighted moments, .0564 for normal derivatives, .111 for the scalar log-width derivative, .000161 for mass and .00269 for mass derivatives. Schlick log-odds absolute P95 was .0303. Exact-pole normal P95 was .0688 across seven widths. The pooled normal maximum was .314, so the remaining off-pole tails warrant explicit scoring during development. These tests exercise the anchor. They do not measure learned anisotropic accuracy.

The FP64 gauge differences were 1.12e-16 in features and 3.18e-14 in the contracted gradient. Across selected spline knots, the FP64 slope mismatch shrank by about 1,000× when the displacement shrank from 1e-8 to 1e-11. The residual model passed the cached-stencil loss backward fixture with finite parameter gradients. The actual V2 development evaluator exercised all 17 inherited checks and both same-target descent calls with the frozen capture layout. [Scalar receipt](anchor-receipt.json)

## Cost and next decision

In the 512-point CPU appearance fixture, V2 forward plus backward took 47.82 ms, versus 43.89 ms for the V1 path in the same test, an increase of about 9%. The V2 fixture's original N and project G controls took 41.69 and 61.51 ms. These are unfitted CPU measurements. The 64-state fitting objective and backward phase took about 8.5 ms in the cached-stencil fixture. The proposed one-fit runtime is 5–10 minutes, with no teacher generation and a two-hour hard watchdog.

The V1 held arrays are used as development evidence. The 512 reserved cells remain unused and unlabeled. Passing development would warrant an independent admission proposal and a native cost check. A development failure would narrow the diagnosis to the anisotropic residual or remaining scalar-anchor tails while preserving the archived V1 result.
