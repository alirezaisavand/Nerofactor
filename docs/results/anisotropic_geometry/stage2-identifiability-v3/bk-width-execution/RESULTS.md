# Sphere B-K roughness mechanism results

The complete frozen diagnostic passed native and file-only verification. It used the original 32 camera-5 rays and the B-K 2k and 4k numeric fields, holding geometry, orientation, minor width, color, metallicity and HDR fixed.

## Width preference reverses between the archived states

Slopes below are per unit increase in physical major width. A negative slope favors widening. Native brackets are descriptive 95% paired-tape intervals over 1,024 draws. Independent numerical proxies are reported separately.

| Archived state | Independent fine FD / numerical proxy | Expected native loss FD | Loss of averaged native radiance FD | Native physical AD | Median bound derivative |
|---|---:|---:|---:|---:|---:|
| 2k | −.11445 / .000639 | −.10106 [−.11017, −.09195] | −.11617 [−.12636, −.10597] | −.11305 [−.14607, −.08003] | .17255 |
| 4k | +.02192 / .001786 | +.00460 [−.01717, +.02637] | +.01696 [−.00953, +.04345] | +.01378 [−.01057, +.03814] | 2.97e-8 |

The wider stencil independently confirms the sign reversal, with slopes −.11416 and +.02237. The independent two-stencil test resolves outward preference on 23/32 rays at 2k and inward preference on 25/32 rays at 4k. An inward change of .01 at 4k reduces the pooled independent loss from .035415 to .035194. The 4k native mean-radiance interval excludes zero at the wider stencil only. The paired report across both stencils therefore leaves the native pooled preference unresolved at 4k.

## Objective, estimator and conditioning

At 2k, the finite-sample Charbonnier effect changes the native slope by **+.01511** [+.01173, +.01849], attenuating the outward preference shared by native and independent routes. The mean-native versus independent slope gap is −.00172 [−.01191, +.00848]. AD minus expected-native FD is −.01199 [−.04612, +.02214]. The data support a common outward photometric preference at this state and a measurable opposing finite-sample loss effect.

At 4k, the nonlinear sampling slope contrast is −.01236 [−.04113, +.01641], and the mean-native versus independent slope gap is −.00496 [−.03145, +.02153]. AD minus expected-native FD is +.00918 [−.01534, +.03371]. These intervals do not establish a native-only outward preference, a forward slope discrepancy or an AD/FD mismatch. They also leave room for effects in either direction at the boundary.

The median local width response to a unit pre-bound eigenvalue step falls approximately **5.8 millionfold** at 4k. Together with the inward independent slope, this establishes a mechanism that can impede recovery from saturation. The two fixed fields cannot attribute the historical transition to one optimizer, estimator or material change, since other fitted parameters differ between 2k and 4k.

## Targeted intervention

Test **one bounded physical-major-width escape step** at the frozen 4k field before proposing a new training history. Compare the existing pre-bound-coordinate update with a physically scaled update using the same signed width information and a predeclared cap on the physical displacement. Keep the original width range and SPD tensor, and assess both steps with independent integrated Charbonnier and paired native tape intervals. The measured compression and independent inward preference make conditioning the most direct intervention to test. The measured 4k intervals give no clear basis for changing the native estimator or suppressing reflected-direction gradients. A successful fixed-field step would motivate a separately authorized matched training ablation.

The A100 worker took 98.09 s. The ten independent integrals used 591,396,864 direction and light slots and passed at worst .000460 absolute and .000875 relative L2. Native work comprised 10,240 calls, 503,316,480 shadow slots and 2,048 reverse sweeps. There were zero optimizer updates, zero checkpoint reads and zero retries.

[Loss curves](loss-curves.png) · [Per-point and pooled measurements](summary.json) · [Frozen analysis](REPORT.md) · [Verification and provenance](execution-manifest.json)
