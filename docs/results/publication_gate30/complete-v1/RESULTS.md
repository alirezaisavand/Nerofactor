# Gate 30 · Official NeRO end-to-end inverse rendering on Bell L1

**PROCEED to independent realistic-object validation.** Gate 30 completed training, both fixed evaluations and file-only verification. Against official NeRO at 100k, Gate 23 gave 88.9% lower unseen-third-light RMSE on 19,701 shared physical observations. Jointly defined full-raster RMSE was 0.00230 for Gate 23 and 0.01770 for NeRO. The result strengthens the case for the practical anisotropic pipeline under unseen illumination on this acquisition. Representation-level evidence comes from the matched Chart/Ambient comparisons. [Verification](verification.json) · [Execution manifest](execution-manifest.json)

## Held rendering

All comparisons use the Bell L1 122/1/5 acquisition at fixed linear radiometry. NeRO retains its official isotropic GGX BRDF and native mixed sampler. Gate 23 uses the anisotropic Kurt/Beckmann framework, different visibility geometry and a different fitting pool. The 10k NeRO checkpoint is exposure-matched progress on its 100k schedule. Both checkpoints come from the same history. Scores pool squared errors and energy across views. The independent routes use each method’s own BRDF and direct visibility. The fitted outer-light route, true L1 and unseen third answer different questions. [Protocol](../../../protocols/BELL_OFFICIAL_NERO_STAGE2_GATE30_V1.md) · [Per-camera component table](per-camera.csv.gz)

| Comparison | Light / renderer | Scope | Pixels | RGB RMSE | Diffuse RMSE | Specular RMSE | RGB rel. L2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NeRO 10k | third | common_valid | 19701 | 0.03499 | 0.02928 | 0.06145 | 0.61420 |
| NeRO 10k | third | own_hits_defined | 20950 | 0.03406 | 0.02849 | 0.05970 | 0.61530 |
| NeRO 10k | third | full_joint_defined | 81920 | 0.01724 | 0.01442 | 0.03019 | 0.61568 |
| NeRO 10k | L1 | common_valid | 19701 | 0.03328 | 0.02302 | 0.05111 | 0.65527 |
| NeRO 10k | L1 | own_hits_defined | 20950 | 0.03239 | 0.02242 | 0.04965 | 0.65624 |
| NeRO 10k | L1 | full_joint_defined | 81920 | 0.01639 | 0.01135 | 0.02511 | 0.65656 |
| NeRO 10k | learned_direct | common_valid | 19701 | 0.02406 | 0.03275 | 0.01093 | 0.47360 |
| NeRO 10k | learned_direct | own_hits_defined | 20950 | 0.02343 | 0.03184 | 0.01065 | 0.47472 |
| NeRO 10k | learned_direct | full_joint_defined | 81920 | 0.01187 | 0.01611 | 0.00539 | 0.47533 |
| NeRO 10k | native_full | common_valid | 19701 | 0.00353 | 0.03252 | 0.03259 | 0.06954 |
| NeRO 10k | native_full | own_hits_defined | 20950 | 0.00391 | 0.03162 | 0.03168 | 0.07917 |
| NeRO 10k | native_full | full_joint_defined | 81920 | 0.00209 | 0.01600 | 0.01602 | 0.08374 |
| NeRO 100k | third | common_valid | 19701 | 0.03592 | 0.03693 | 0.06911 | 0.63060 |
| NeRO 100k | third | own_hits_defined | 20950 | 0.03497 | 0.03591 | 0.06716 | 0.63178 |
| NeRO 100k | third | full_joint_defined | 81920 | 0.01770 | 0.01817 | 0.03396 | 0.63214 |
| NeRO 100k | L1 | common_valid | 19701 | 0.03526 | 0.02957 | 0.05755 | 0.69416 |
| NeRO 100k | L1 | own_hits_defined | 20950 | 0.03432 | 0.02876 | 0.05594 | 0.69533 |
| NeRO 100k | L1 | full_joint_defined | 81920 | 0.01737 | 0.01456 | 0.02829 | 0.69561 |
| NeRO 100k | learned_direct | common_valid | 19701 | 0.02542 | 0.03536 | 0.01196 | 0.50053 |
| NeRO 100k | learned_direct | own_hits_defined | 20950 | 0.02475 | 0.03438 | 0.01166 | 0.50142 |
| NeRO 100k | learned_direct | full_joint_defined | 81920 | 0.01253 | 0.01739 | 0.00590 | 0.50198 |
| NeRO 100k | native_full | common_valid | 19701 | 0.00342 | 0.03512 | 0.03532 | 0.06727 |
| NeRO 100k | native_full | own_hits_defined | 20950 | 0.00379 | 0.03414 | 0.03436 | 0.07673 |
| NeRO 100k | native_full | full_joint_defined | 81920 | 0.00203 | 0.01727 | 0.01738 | 0.08144 |
| Gate 23 | third | common_valid | 19701 | 0.00397 | 0.00318 | 0.00202 | 0.06977 |
| Gate 23 | third | own_hits_defined | 19838 | 0.00434 | 0.00345 | 0.00212 | 0.07625 |
| Gate 23 | third | full_joint_defined | 81920 | 0.00230 | 0.00183 | 0.00106 | 0.08196 |
| Gate 23 | L1 | common_valid | 19701 | 0.00364 | 0.00270 | 0.00224 | 0.07165 |
| Gate 23 | L1 | own_hits_defined | 19838 | 0.00396 | 0.00294 | 0.00236 | 0.07807 |
| Gate 23 | L1 | full_joint_defined | 81920 | 0.00210 | 0.00159 | 0.00117 | 0.08413 |
| Gate 23 | learned_direct | common_valid | 19701 | 0.00222 | 0.00115 | 0.00221 | 0.04380 |
| Gate 23 | learned_direct | own_hits_defined | 19838 | 0.00271 | 0.00163 | 0.00233 | 0.05346 |
| Gate 23 | learned_direct | full_joint_defined | 81920 | 0.00155 | 0.00104 | 0.00116 | 0.06200 |
| Gate 23 | native_full | common_valid | 19701 | 0.00227 | 0.00115 | 0.00224 | 0.04465 |
| Gate 23 | native_full | own_hits_defined | 19838 | 0.00275 | 0.00164 | 0.00235 | 0.05421 |
| Gate 23 | native_full | full_joint_defined | 81920 | 0.00156 | 0.00104 | 0.00117 | 0.06264 |

The held acquisition contains 81,920 jointly defined raster pixels. Each method also has full own-raster coverage, so its full own and joint scores agree. The native sRGB reconstruction scores in the numeric tables use the archived uint8 RGB targets and native transfer. Native linear reconstruction includes outer and learned inner illumination where available. The native NeRO zero-inner control holds the actual directions fixed. The independent route is a deterministic hemisphere integral with the physical GGX distribution, Fresnel and geometry terms. Differences to native zero-inner include the proposal PDF, estimator stabilizers, angular support, quadrature and numerical differences. [Native reconstruction](native-reconstruction.pdf) · [Third light, 10k](held-10000-third.pdf) · [Third light, 100k](held-100000-third.pdf)

From 10k to 100k, NeRO’s native full RGB RMSE improved by 3.3% on common valid support. Its independent unseen-light RMSE increased by 2.7% and true-L1 RMSE increased by 5.9%. Gate 23 reduced independent error on all five views under both reference illuminations. The 100k unseen-light advantage remains 87.0% on the full raster. The estimator distinction matters for original-light reconstruction: the NeRO material/light field gives .00342 native full RMSE, .00593 native zero-inner RMSE and .02542 independent estimated-outer RMSE on the same qualified observations.

The official sampler weights each specular sample using the weighted density of the proposal that generated it. The diffuse and specular portions retain distinct probabilities in the concatenated denominator, alongside native epsilon terms. The independent GGX integral uses uniform solid-angle quadrature on the hemisphere with the native distribution, geometry and Fresnel functions. At 100k the native zero-inner and independent-direct predictions differ by .02289 RGB RMS over all NeRO hits. The corresponding native inner-light contribution is .00478 RMS on common valid pixels. The fixed-proposal zero-inner control separates the native inner component from differences between estimators. Their residual magnitudes also depend on angular support and visibility conventions. [Pinned native sampling and shading](https://github.com/liuyuan-pal/NeRO/blob/89166a96ea81141dfeec5ba0fc541ccaec92aae4/network/field.py#L970-L1034)

| Held camera | Common valid | Third RMSE · NeRO 10k / 100k / Gate 23 | True L1 RMSE · same order | Estimated direct RGB RMSE · same order |
| --- | --- | --- | --- | --- |
| 11 | 4345 | 0.04344 / 0.04631 / 0.00422 | 0.03261 / 0.03550 / 0.00349 | 0.02136 / 0.02250 / 0.00211 |
| 105 | 3583 | 0.02778 / 0.02803 / 0.00289 | 0.03473 / 0.03679 / 0.00354 | 0.02437 / 0.02585 / 0.00230 |
| 114 | 3453 | 0.03140 / 0.03088 / 0.00402 | 0.02850 / 0.03012 / 0.00370 | 0.02505 / 0.02655 / 0.00227 |
| 17 | 4327 | 0.03945 / 0.03976 / 0.00537 | 0.03140 / 0.03273 / 0.00367 | 0.02484 / 0.02616 / 0.00218 |
| 76 | 3993 | 0.02749 / 0.02813 / 0.00241 | 0.03815 / 0.04005 / 0.00380 | 0.02480 / 0.02621 / 0.00228 |

## Physical scalar recovery and illumination

Base-color and metallicity errors use identical valid Oracle correspondences. Signed biases are prediction minus truth. These parameters sit within different BRDF families. NeRO’s native roughness is reported as GGX alpha and the native perceptual square root. Beckmann widths, directors and world Q are available only for Gate 23. [Material maps](scalar-materials.pdf) · [Illumination maps](outer-illumination.pdf)

| Comparison | Physical pixels | Base-color MAE | Signed RGB bias | Metallic MAE | Signed metallic bias | Light raw / gain-aligned rel. L2 | Evaluation-only gain |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NeRO 10k | 19701 | 0.25366 | 0.21624 / 0.33498 / 0.20252 | 0.56755 | 0.56755 | 0.86990 / 0.58208 | 4.87841 |
| NeRO 100k | 19701 | 0.25682 | 0.21766 / 0.33908 / 0.20724 | 0.64554 | 0.64554 | 0.88201 / 0.62438 | 4.93900 |
| Gate 23 | 19701 | 0.01968 | -0.02233 / -0.00794 / 0.02801 | 0.02323 | -0.01549 | 0.32726 / 0.30413 | 1.14530 |

NeRO’s median metallicity increases from .797 at 10k to .893 at 100k. The number of common pixels with metallicity at least .98 increases from 3 to 5,506 of 19,701. Base color is also biased upward in all channels. The 100k outer light’s spherical mean channels are about .049 compared with true L1’s .140–.167. Gain alignment reduces the outer-light error from .882 to .624, leaving substantial directional and chromatic mismatch. In native full images, the 100k diffuse and specular residual cosine is −.995 on common support, compared with −.229 for Gate 23. The opposing NeRO component errors of .03512 and .03532 RMS largely cancel in total RGB. [Compensation and saturation diagnostics](compensation-diagnostics.json)

The archived light tables retain the spherical RGB mean, raw peaks, flux and means near each of the six L1 lobes. Global gain alignment is a diagnostic and never changes a reported prediction. True L1 is the target for the position-independent outer light, while its learned inner term varies with surface position and outgoing reflection. Native zero-inner subtraction measures its contribution on fixed samples. True-L1 and third-light substitutions use direct-only rendering.

| Comparison | Diffuse / specular / RGB inner-light RMS on shared pixels | Native-direct vs independent RGB RMSE on all NeRO hits | Common RGB fixed-light / estimated-light-shift RMS | RGB material-geometry × lighting cross term |
| --- | --- | --- | --- | --- |
| NeRO 10k | 0.00041 / 0.00378 / 0.00411 | 0.02177 | 0.03328 / 0.05420 | -204.90281 |
| NeRO 100k | 0.00027 / 0.00461 / 0.00478 | 0.02289 | 0.03526 / 0.05628 | -222.47997 |
| Gate 23 | No learned inner | Separate legacy analysis | 0.00364 / 0.00308 | -1.05183 |

The cross term is twice the dot product of the true-L1 residual and the estimated-minus-true-L1 substitution. A negative term indicates cancellation. Geometry and material are combined in the first residual for NeRO. Gate 23’s fixed receiving-field control separates ordered geometry, material and light substitutions. On these common points, the associated RGB residual RMS values are .00202, .00304 and .00308. All cross terms are retained in the endpoint reports. Ordered residuals describe the observed compensation. Causal attribution would require an isolated intervention.

## Geometry, support and numerical convergence

| Comparison | Oracle foreground | Method hits | Missing | Excess | Invalid common | Shared background (both methods and oracle) | Prediction undefined |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NeRO | 19846 | 20950 | 17 | 1121 | 78 | 60950 | 0 |
| Gate23 | 19846 | 19838 | 22 | 14 | 85 | 60950 | 0 |

The remnant sphere closure remains in the official extraction. Unmatched geometry is retained in the RGB denominators. NeRO’s Gate 30 geometry support derives from the official extraction, with only ten exact-zero-area faces removed. Gate 29’s separate common-extraction local-normal advantage and larger excess stay in that study’s scope. The visibility summaries use each mesh’s own hemisphere, so changes combine occlusion, surface frame and position. At 100k, missing, excess and invalid-common pixels account for 29.6% of NeRO’s native full squared RGB error and .79% of its independent third-light error. The third-light gap is also present on identical qualified points. Undefined RGB predictions total zero. Physical labels are undefined for the 1,199 NeRO and 99 Gate 23 receiving hits that are excess or invalid common correspondences. [Complete support and component counts](per-camera.csv.gz)

| Endpoint | Largest coarse/fine component RGB change | Largest component relative L2 | Refined pixels | Unseen residual coarse/fine RMS · NeRO / Gate 23 |
| --- | --- | --- | --- | --- |
| 10000 | 0.00220004 | 0.00050596 | 1 | 0.00001461 / 0.00000982 |
| 100000 | 0.00228502 | 0.00051323 | 1 | 0.00001453 / 0.00000982 |

## Execution costs and publication decision

| Phase | Fitting exposures | Native shader calls | Native shadow slots | Independent shadow directions | Wall seconds |
| --- | --- | --- | --- | --- | --- |
| NeRO Stage II training | 51,200,000 | 100,260 | 39,388,938,240 | 0 | 6079.77 |
| Gate 23 material training | 5,120,000 | 61,506 | 45,853,851,648 | 0 | 2844.22 |
| NeRO held 10,000 | 0 | 126 | 32,179,200 | 6,870,138,880 | 625.01 |
| NeRO held 100,000 | 0 | 126 | 32,179,200 | 6,870,138,880 | 630.91 |

NeRO trained on 518,791 mesh-derived fitting rows, giving 98.691 effective exposures per row at 100k. Gate 23 used 491,272 fitting rows and 10.422 effective passes. Both methods use 512 observations per update. Their sample counts, validation and checkpoint cadence, light branches, and runtime differ. NeRO’s two held evaluations used 6.870 billion directions each. Its 100k material training plus official Stage I training took about 8.98 hours. Gate 22 geometry plus Gate 23 material training took about 11.67 hours, using separate archived runs with their recorded host qualifications. Those totals cover the native training phases, including scheduled validation. Acquisition and endpoint rendering have separate costs. [Gate 29 geometry time](../../publication_gate29/complete-v3/RESULTS.md) · [Gate 22 geometry time](../../publication_gate22/complete-v2/RESULTS.md) Hardware costs are measured rather than inferred from update counts. All mandatory native gates passed. The 122 fitting camera witnesses had maximum origin and direction errors of 1.19e−7 and 9.85e−8, and the human-coordinate poses matched exactly. The four independent foreground intersection witnesses had a maximum depth difference of 8.99e−8 and position difference of 1.19e−7. Four background witnesses agreed on a miss. The natural 1k checkpoint reproduced 85 tensors and the Adam state. The frozen execution used three fresh owned checkpoint reads and zero historical loads or additional truth-reference integrations. All three native containers were recorded absent and native, verifier, and host exit codes were zero. [Runtime and counters](work-and-runtime.json) · [Native training](train-receipt.json.gz)

Keep Gate 22/23 as the practical pipeline and Gate 29 as the external geometry baseline. The single-seed Bell result strengthens the whole-recipe claim. The controlled representation experiments provide the separate evidence for Final-Ambient. For Bear, retain the prospectively fixed 86/1/10 split and settle the two archived mask inventories from fitting-image provenance before opening held evidence. Verify calibration and aligned reference geometry. Limit real-object claims to what the available geometry, radiometry and illumination can support. Leave the external anisotropic comparison open. Gate 27 C remains the leading future appearance candidate, with integrated SPD reconstruction blocked. [Contribution inventory](../../../PAPER_EVIDENCE_MATRIX_GATE30.md) · [Research backlog](../../../RESEARCH_BACKLOG_GATE25.md)
