# Sphere Stage-II identifiability V2 stopped during B-K training

V2 passed the frozen 512-draw native admission, all independent fitting-reference checks and the local sensitivity gate. B-K then stopped while backpropagating attempted update 116. The recorded error was `Nonfinite parameter gradient: rotation_predictor.6.bias`. B-K completed 115 optimizer updates. B-L, C-K, C-L and held evaluation did not start. The host and B-K exited with code 1, and the host verified that both containers were absent. No retry or protocol change was made.

## Native compatibility and prospective fitting support

The first 32 V2 draws reproduced V1 exactly, including component values and the saved direction, incident RGB and hit witnesses. V2 had 512 distinct diffuse direction hashes and 512 distinct specular direction hashes. The independent reference estimates were bit-identical to V1 on the authored panel.

| Cumulative draws | Diffuse SE | Specular SE | Total RGB SE | RGB pooled mean difference / allowance | Total RGB verdict |
|---:|---:|---:|---:|---:|---|
| 32 | .006749 | .029358 | .030590 | .037926 / .196750 | Fails precision |
| 64 | .004645 | .020776 | .021721 | .024690 / .143537 | Fails precision |
| 128 | .003244 | .014676 | .015183 | .013352 / .104311 | Pass |
| 256 | .002305 | .010208 | .010534 | .008367 / .076418 | Pass |
| 512 | .001607 | .007237 | .007430 | .006398 / .057799 | Pass and admitted |

The frozen pooled SE limits were .010548 for diffuse, .019421 for specular and .021227 for total RGB. Every prefix had zero channels outside its uncertainty-adjusted component agreement bound. At 512 draws the pooled mean discrepancy relative L2 was .01560 for diffuse, .01042 for specular and .01004 for total RGB. Only the final prefix determined admission. [Compatibility figure](authored-compatibility.png) · [All component statistics and prefix identity checks](native-compatibility.json)

The independent aligned-grid witness passed at height 4096. Its maximum cross-rule component difference was 4.92e-6 and its largest relative L2 was 2.06e-4. The chart versus Ambient tensor reconstruction differed by at most 2.60e-8 at the authored points. Every predeclared width, orientation, base-color and metallicity perturbation exceeded its numerical proxy. The local total-RGB response matrix resolved seven of seven directions under the frozen proxy rule. The smallest singular value was .01752 against a three-times-proxy level of .00139. This measures local sensitivity at the authored states. It does not establish that the optimization can recover the parameters, or resolve material–illumination compensation.

The file-only verifier admitted the sealed references for both target families on the shared Oracle panel. Reference generation took 87.83 s and used 1,455,423,488 independent direction slots, the same number of light-direction slots, and 18,874,368 native compatibility shadow slots across 512 shader calls.

## B-K training failure

The frozen initialization, initial chart/Ambient parity, physical tensor gate and fixed-light parameter checks passed. The final recorded successful update had a finite preclip gradient norm of .12614. The saved sampler records and index bytes match the frozen stream through the next batch, at zero-based iteration 115 with Gaussian seed 603300115. This accounts for 58,880 photometric exposures from completed updates and 59,392 attempted exposures. The native worker counted 126 shader calls and 91,693,056 shadow slots in 9.18 s. No checkpoint was emitted or read. Only the step-0 validation capture exists, and the native complete-history cleanup flag was false at the stop. [Failure trace](stop-console.txt) · [Execution and artifact manifest](execution-manifest.json)

The fixed HDR callback differentiates spherical lookup coordinates through material-dependent reflected directions. In a four-vector synthetic CPU probe using the pinned Torch 1.8.1 runtime, a near-pole FP32 direction rounded `z / norm(d)` to ±1. The lookup returned finite RGB while the `acos` backward path returned NaNs. Directions away from this rounding boundary had finite gradients. This reproduces a concrete failure mode in the executed lookup, while the actual failing B-K incident directions and adjoints were not captured. The probe does not identify the exact failing ray or establish that the lookup was the sole source of the native error. [Pinned CPU evidence](hdr-pole-cpu-witness.txt)

The successful reference admission resolves the V1 forward-estimation precision blocker. The experiment provides no factorial estimates, independent learned-material relighting, or endpoint evidence for attributing roughness saturation to transport mismatch or learned illumination. The next technical check is a focused HDR direction-gradient validation that preserves the admitted forward radiometry and original training objective. All previously accepted Sphere and Smoothcylinder findings remain in force.
