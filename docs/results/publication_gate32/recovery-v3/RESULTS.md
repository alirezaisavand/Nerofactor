# Gate 32 V3 · Verified Bear mask × stability factorial

**PROCEED with the six-cell evidence.** Four new 1,000-update histories passed and the combined file-only verifier authenticated the two reused .3-mask V2 cells. The original V1 startup failure and V2 failed .1/3 prefix remain unchanged. All four new arm exits, verification and the host exited zero. The scientific comparisons use one seed, fixed Bear development views and 64³ early geometry. [Verification](verification.json) · [All snapshots and factorial contrasts](stability-and-gradients.json) · [Geometry trajectories](initialization-trajectories.pdf)

The material batch finished before this batch started. The transient serial handoff could not import SciPy from its default host Python and stopped before allocating the geometry output. The authorized geometry launch then used the existing host Python and the unchanged tracked launcher, clean reviewed checkout, image, freeze and fresh output. Only this launch reached native execution. [Preserved handoff log](serial-handoff.txt) · [Execution manifest](execution-manifest.json)

## What happened at iteration 749

The fresh .1/3 run reproduced the V2 failed prefix at the available boundaries. The saved SDF, voxel meshes, fixed fit-panel mask and opacity arrays at steps 0, 100, 250 and 500 matched bitwise. The CPU and CUDA RNG hashes, native gradient norms and actual SDF parameter-update norms matched at all six V2 probes that had completed. The mixed-provenance verifier also binds the same initial state, ordered ray prefix and fixed fitting panel across all six histories. The original .3/3 Gate 31 reference witnesses remain preserved. [V2 prefix and reference parity](../failed-v2/RESULTS.md)

| Iteration 749 observer on the same native graph | Residual L2 | Unchanged tolerance | Outcome |
| --- | ---: | ---: | --- |
| Native-weighted V3 | 0.0000544 | 0.0402951 | Pass |
| Legacy V2 | 0.0957505 | 0.0403009 | Fail |

There were 49 inner candidates and one positive hinge of 0.0003671. The mean hinge, 7.49e-6, was below the 1e-5 scalar switch even though one individual hinge exceeded it. The native inner expression divided the mean by 0.001 and produced weighted loss 0.01131. The V3 weighted inner gradient norm was 199.517 versus 199.546 under the legacy measurement. The combined mask norm was .328 and the native aggregate norm was 199.547. The mask–stability cosine was −.420. The actual Adam SDF displacement norm was .0861, about four times the .1/1 displacement at iteration 749 (.0218). Gradient and parameter-update norms differ because Adam uses accumulated and parameterwise-scaled moments.

The paired probe reproduces the old check failure while passing the repaired check against the same native backward, without changing the original loss, optimizer or tolerance. The large stability derivative and the dominant difference in its component norm are consistent with FP32 sensitivity to the placement of weighting and gradient accumulation. The original failed V2 probe did not seal its numeric residual or component vectors, and the paired test does not isolate one CUDA operation. Numerical nondeterminism remains an alternative for differences without a matched captured witness. [Paired probe and fixed panel](m01-s3-receipt.json)

## Rare activation and foreground/background gradients

In the four V3 histories the outer hinge never activated. All 41 updates with a positive inner hinge included at least one individual hinge above 1e-5. The mean stayed below the scalar switch on four positive updates. The archive provides fixed-probe measurements only for .3/3 and .3/1. Their zero stability gradients at those probes leave between-probe activity unknown.

| Mask / stability | Positive updates | Mean switch on | First–last pre-update iteration | Longest consecutive run | Maximum individual hinge | Maximum weighted inner loss |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| .1 / 3 | 12 | 9 | 551–893 | 3 | .01036 | .01131 |
| .1 / 1 | 17 | 16 | 551–990 | 3 | .02010 | .00546 |
| 1 / 3 | 4 | 4 | 724–990 | 2 | .01506 | .000449 |
| 1 / 1 | 8 | 8 | 724–990 | 2 | .01826 | .000170 |

At activated iterations, the nearest observed inner mean distances from the 1e-5 switch were 2.51e-6, 1.00e-6, 1.13e-6 and 1.84e-5 in table order. Across 48 fixed probes from the six complete histories, the stability gradient was nonzero only in the .1/3 iteration-749 probe. All 48 foreground/background cosines were negative (range −.960 to −.727). In the .3 reference initialization the two weighted norms were .289 and 1.825 with cosine −.844. The combined norm was 1.589 versus 2.115 for the sum of norms. The .1 and 1 masks initially gave combined norms .530 and 5.296, respectively. By step 499 the .3 combined norm was .296 despite a component norm sum of 1.623. These gradients favor preserving foreground/background separation in follow-up work. They do not establish the long-run effect of either term. [Stability and gradient figures](stability-activation-gradients.pdf) · [48-probe component table](fixed-probe-gradients.csv)

## Whole object and scan regions

All three within-mask stability pairs had bitwise-identical SDF grids through 500 updates. By 750, the weak, reference and strong masks had 2,189, 322 and 41 differing grid signs across their stability pairs. At 1,000 the differences were 571, 174 and 10. In the weak-mask pair the first logged violations occurred at iteration 551, with the large .1/3 gradient measured before the 750 snapshot. Its supported negative SDF volume grew from .07935 at 500 to .14013 at 750, versus .07035 for .1/1 at 750. By 1k it had returned to .08210 versus .06303. This timing supports investigating stability activity during shape formation. The snapshots cannot assign the evolution to a single event or measure fine tray detail.

| Mask / stability | IoU | Precision | Recall | Missing / excess rays | Depth median / p95 | Signed normal median / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| m03-s3 | 0.6951 | 0.9675 | 0.7118 | 101,349 / 8,409 | 0.081 / 0.276 | 32.2° / 84.4° |
| m03-s1 | 0.7030 | 0.9612 | 0.7235 | 97,220 / 10,269 | 0.078 / 0.276 | 32.0° / 82.0° |
| m01-s3 | 0.7297 | 0.9489 | 0.7596 | 84,542 / 14,397 | 0.077 / 0.288 | 31.8° / 81.8° |
| m01-s1 | 0.6742 | 0.9733 | 0.6868 | 110,113 / 6,624 | 0.083 / 0.271 | 32.8° / 83.7° |
| m10-s3 | 0.6862 | 0.9658 | 0.7033 | 104,339 / 8,760 | 0.079 / 0.273 | 31.8° / 81.5° |
| m10-s1 | 0.6853 | 0.9658 | 0.7023 | 104,676 / 8,743 | 0.080 / 0.273 | 31.9° / 81.6° |

The held whole-object reference has 351,630 scan-hit rays. Depth and signed-normal metrics use valid same-pixel comparisons and retain their respective eligibility counts. All 1k coarse candidates were single edge-connected components with no open boundary edges. Bidirectional sampled surface mean L1 ranged from .05258 to .05380, with differing accuracy/completeness tails. The fixed strong masks increased silhouette IoU at 500 (.7859 versus .7346 at the reference mask) and dropped below both reference cells by 1k. Higher IoU at an intermediate step is not evidence of better final surface geometry.

Each cell below is missing rays / p95 absolute depth at 1k. The scan reference inventories are 63,071 floor, 20,199 inner wall, 16,262 rim and 201,427 body rays. Excess rays lack a reference-derived region and are counted in whole-object support above. [Region-specific trajectories](geometry-region-trajectories.pdf)

| Mask / stability | Tray floor | Inner walls | Rim | Body |
| --- | ---: | ---: | ---: | ---: |
| m03-s3 | 264 / 0.297 | 14,130 / 0.311 | 10,735 / 0.119 | 63,019 / 0.198 |
| m03-s1 | 510 / 0.300 | 14,054 / 0.321 | 10,591 / 0.126 | 58,552 / 0.194 |
| m01-s3 | 46 / 0.318 | 12,737 / 0.360 | 9,601 / 0.134 | 52,691 / 0.165 |
| m01-s1 | 942 / 0.289 | 14,984 / 0.290 | 11,074 / 0.129 | 67,153 / 0.209 |
| m10-s3 | 702 / 0.295 | 14,716 / 0.326 | 11,046 / 0.124 | 63,020 / 0.191 |
| m10-s1 | 762 / 0.294 | 14,725 / 0.324 | 11,049 / 0.125 | 63,142 / 0.192 |

At 1k, increasing stability from 1 to 3 changed IoU by +5.55 percentage points at mask .1, −0.78 at mask .3 and +0.09 at mask 1. The interaction contrasts relative to mask .3 were +6.34 and +0.87 points. Relative to .3 at stability 3, the weaker mask gained 3.45 points and the stronger mask lost .90. At stability 1, they lost 2.88 and 1.77 points. Averaged descriptively over stability, mask .1 was +.29 points versus .3 and mask 1 was −1.33. Averaged over all masks, stability 3 was +1.62 points versus 1. One development seed supports conditional contrasts, with no uncertainty estimate for seed or scene generalization.

The weak-mask/high-stability cell had 16,807 fewer missing rays and 5,988 more excess rays than .3/3. Its stronger tray-floor coverage coexisted with larger median floor depth error (.167 versus .156) and worse p95 floor/wall depth. Meanwhile body median depth improved (.054 versus .063). The weak-mask interaction relative to .3 was −29,700 missing rays, +9,633 excess rays and +.0163 median floor depth. Support, accuracy and tails therefore favor different early configurations. No eventual tray recovery or winning schedule is established. The machine summary retains all snapshot-level marginal, conditional and interaction effects, regional depth and normal distributions, tail counts, and fitted opacity. [Full derived results](stability-and-gradients.json)

## Work and next experiment

The four V3 cells each used 512,000 training rays, 81,920,000 training slots, 49,152 validation rays and one owned 1k checkpoint read. Each used 64 fixed-probe component reverses, plus eight legacy reverses once in .1/3. The 4,000 detached stability rows reused existing forwards. Summed native wall times were 735.85 s and recorded stability logging took 3.55 s across the four cells. The recording timer omits other diagnostic overhead. Peak allocated CUDA memory was 9.63 GiB and peak host RSS 12.63 GiB. The accepted six-cell verifier used 70,778,880 raster ray positions and 18,000,000 nearest-distance queries. No historical geometry checkpoint was deserialized and no checkpoint was continued beyond 1k.

The most direct next test is one prospective normalization comparison at fixed weak-mask/high-stability settings. Hold the hinge, sample support, coefficient schedule and other losses fixed, and isolate the inner denominator behavior around the observed mean-hinge switch. Establish whether the rare gradient pulse changes tray and body trajectories with the same fixed diagnostics. A 300k comparison is justified only after that mechanism is isolated, and should retain separate geometry accuracy and coverage criteria. Foreground-only and background-only variants remain high-priority controls because the mask gradients cancel strongly. Reserve independent confirmation. Sphere reference authentication remains pending, and Smoothcylinder remains the reserved anisotropic scene. No subsequent history was launched.
