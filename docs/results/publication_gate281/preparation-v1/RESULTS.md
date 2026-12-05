# Gate 28.1 · Support-aware SPD moments and external geometry readiness

**SPD reconstruction remains blocked. Proceed with official NeRO Stage I preparation.** The smooth-gauge change fixed the measured near-normal jump. All three support-aware rules worsened the two extreme grazing normal Jacobians. Keep Gate 22/23 as the practical pipeline and Gate 27 C as the leading integrated feature representation. [Predeclared fixture](../../../protocols/GEOMETRY_SPD_SUPPORT_GATE281_V1.md) · [Gate 28 evidence](../../publication_gate28/preparation-v1/RESULTS.md)

## Numerical decision

The successor blends the unnormalized harmonic integrals and masses with a smoothstep of squared tangent-view length. Its differentiated angular transform concentrates nodes near the support transition at a=0. Both gauges are constructed only in the near-normal blend band. The physical SPD map, harmonic layout, energy definition and radius-six numerical tail bound remain in place. The inherited frame selector still gives finite-order chart dependence in the fixed-gauge part of the blend. [Successor implementation](../../../../scientific_variants/geometry_spd_support_gate281.py)

| Slots per gauge | Stress feature max | Normal Jacobian p95 / max | Tensor Jacobian p95 | Reflectance mass / mass-Jacobian p95 |
| ---: | ---: | ---: | ---: | ---: |
| 320 | .483 | 8.718 / 10.182 | .135 | .000222 / .0169 |
| 480 | .386 | 7.105 / 7.867 | .091 | .000030 / .00116 |
| 768 | .351 | 5.277 / 5.589 | .050 | <.00001 / .000156 |
| Gate 28 radius-768 | .240 | 1.797 / — | .048 | — |
| Frozen stress limit | .400 | .350 / — | .350 | — |

On the three fixed near-normal seam slices the 768-slot extrapolated feature jump was below 8e-15 relative. Its maximum feature difference under the .37-rad chart rotation was .0347 across the stress rows. Autograd Jacobian products and the direct reverse-mode contraction agreed within 1.5e-14. The comparison uses the independent order-64 reference at the unchanged .001 radian step. The archived order-48/64 changes were below .00036 on the two grazing rows, with reference step changes below .00003. [Stress decisions and reference convergence](stress.json)

| Case | Outgoing cosine | Reference normal Jacobian norm | 768-slot absolute derivative error | 768-slot relative error | Archived radius-768 relative error, half step |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 1.000000 | 83.824 | 4.688 | .056 | .057 |
| 25 | 1.000000 | 11.596 | 1.139 | .098 | .098 |
| 26 | .999236 | 7.617 | .466 | .061 | .040 |
| 27 | .999159 | 5.626 | .388 | .069 | .547 |
| 28 | .999848 | 4.125 | .00012 | .00003 | .00002 |
| 29 | .012217 | 6.588 | 30.938 | 4.696 | .949 |
| 30 | .026177 | 2.332 | 13.037 | 5.589 | 2.254 |
| 31 | .573576 | 14.620 | .00090 | .00006 | .00004 |

The new angular map reallocates nodes across each quadrant. Loss of resolution away from the crossing is a plausible explanation for the poor harmonic moments even with accurate masses. These results identify a discretization failure on the fixed grazing cases. They leave the cause of that particular redistribution error unisolated. [320 slots](stress-320.json) · [480 slots](stress-480.json) · [768 slots](stress-768.json)

The predeclared stop fired before the 32-row panel, independent confirmation and CPU timing. Accordingly, no new nominal or complete forward/backward cost result exists and a native SPD GPU witness is unwarranted. The earlier 10.8× cost belongs to Gate 28's original 768-slot rule. This batch consumed 1,567,232 directional slots in 10.18 seconds plus 192 slots in two passing focused tests. The four-thread process peaked at 575.5 MiB including independent integration. Retain smooth gauge blending. Defer more quadrature sweeps and consider a symmetry-preserving compact moment approximation with explicit derivative admission and separate physical masses if appearance research resumes. Training a surrogate would need its own experiment and authorization. [Fixture receipt](receipt.json) · [Focused tests](tests.txt)

## Official NeRO and independent objects

Retrieved and verified the official NeRO snapshot and pinned dependencies, then staged 123 exact Bell L1 RGB images and numeric camera rows in an isolated source-bound input root. The one-history proposal uses the official isotropic appearance and unmasked Bell objective and preserves both the official extraction and the shared-policy extraction of the same 300k field. Qualify the native runtime and launcher before execution. [Complete source inventory](nero-source-and-dependencies.json) · [Split-safe RGB stage](nero-acquisition-verification.json) · [One-history NeRO proposal](../../../protocols/BELL_OFFICIAL_NERO_STAGE1_GATE281_V1.md)

- **Cat.** Gate 18 admits 16 directional-L1 fitting, one validation and five held views. This can support a separately labeled sparse geometry comparison. It falls short of a comparable 122-view dense fit. That would require reference generation and camera admission for 106 additional fitting cameras while reusing the existing 22. Historic RGB is a different acquisition. The pretrained mesh serves as the benchmark-defined oracle. Keep Cat as independent material evidence and defer the extra reference generation. [Gate 18 scope](../../../protocols/CAT_INDEPENDENT_CONFIRMATION_GATE18_V1.md) · [Cat results](../../publication_gate18/complete-v6/RESULTS.md)
- **GlossyReal Bear.** Use a fixed 86/1/10 partition from lexicographic COLMAP filenames. Reserve positions 4, 14, …, 94 for held and position 48 for validation (1484.jpg, COLMAP ID 49), using zero-based positions. Use exact 768×1024 processed RGB, aligned camera poses and intrinsics scaled from 2736×3648. Replay the same pose convention and upstream scene center/scale and up/forward normalization based on the supplied object point cloud. Keep the separate aligned reference mesh evaluation-only and verify its coordinate alignment without held-based fitting. Preserve upstream NeRO's real-scene background and camera-plane-light behavior. Run the project Gate 22-style geometry arm only after image-only fitting-mask provenance and alignment admission. Bear's 97 binary grayscale masks differ from the 97 composited RGBA alpha masks on 5,618,713 pixels. This discrepancy requires a documented mask choice before geometry execution. Record the method-level difference in mask consumption and compare on common geometry and held RGB support. Reserve any calibrated physical material or relighting claims for acquisitions with suitable truth. [Fixed split and asset checks](independent-objects.json) · [Official Bear config](https://github.com/liuyuan-pal/NeRO/blob/89166a96ea81141dfeec5ba0fc541ccaec92aae4/configs/shape/real/bear.yaml)
- **Sphere.** Retain the mask-free stress candidate. Use the archived separate masks as evaluation silhouettes because RGB alpha is opaque. The nominal test images are missing and mesh/checkpoint lineage remains unverified. [Sphere inventory](../../publication_gate28/preparation-v1/RESULTS.md)

The next publication-relevant execution is a single official NeRO Stage I fit on Bell L1. Complete its persistent native launcher and run it only after source/freeze/output-bound approval, with an internal mandatory runtime and 1k lifecycle gate. Keep new SPD, Cat reference generation and Bear training deferred. [NeRO proposal](../../../protocols/BELL_OFFICIAL_NERO_STAGE1_GATE281_V1.freeze.json)
