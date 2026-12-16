# Sphere V2 native admission stopped before geometry training

The single authorized batch stopped at **Native composed gradient FD differs**. Both the native worker and the persistent tmux launcher exited with code 1. The host verified removal of the owned Docker container. The native success-cleanup flag stayed false because the worker failed before successful finalization. Both conditional histories remained unstarted. There are zero optimizer updates, checkpoint reads, extractions and held geometry predictions. The 50k promising/harmful/inconclusive rubric has no measured endpoint to classify. [Native receipt](native-evaluation.json) · [Traceback](native-console.txt) · [Execution manifest](execution-manifest.json)

## Admission evidence

| Check | Observed result |
|---|---|
| Source, acquisition, runtime and plugin | Executed the exact frozen source and acquisition on an A100 80 GB PCIe, with PyTorch 1.8.1+cu111. All 19 JIT cache identities passed. The loaded plugin SHA-256 was `415d946526fc8e8a0f6180a4de009eaab123d2d7404bcca38ac61308af1f80b0`. |
| FG texture | Maximum absolute error 0 across three probes. |
| FP32 CPU/CUDA replay | Six cases. Maximum feature difference 1.19e-7, maximum first-derivative difference 3.81e-6, finite curvature. |
| Native render/backward replay | Maximum absolute replay difference 0 in N, I-A and T-A. Finite SDF gradients, matched I-A/T-A initialization, initial RGB within the frozen tolerance and identical sampled RNG witnesses. The initialization and RNG evidence covers the fixture. Training-stream parity remains unmeasured. |
| Archived CPU own-mass nuisance probe | I-A/T-A had 2/12 and 1/12 wrong profiled directions and .007896/.003851 held linear-RGB RMSE. These satisfy the CPU thresholds on file-only replay. |
| Native compositor and shared nuisance | Mandatory AD/finite-difference assertion failed. Pooled and per-light native transfer metrics, held RGB, nuisance spectra and the numerical discrepancies at the first failing case were never written. |
| Runtime | I-A and T-A separately exceeded the frozen 1.30× ceiling, so even an otherwise successful compositor check would leave this batch ineligible for geometry training. |

## Runtime and GPU memory

The timings are for the matched 512-ray render/backward fixture at step 15,001, with 160 final sample slots per ray. Each arm ran two replays, five warmups and twelve measured calls.

| Arm | Median (ms) | Measured range (ms) | Time vs. N | Peak allocated (GiB) | Peak reserved (GiB) |
|---|---:|---:|---:|---:|---:|
| Original NeRO | 78.87 | 77.88–79.05 | 1.000× | 5.96 | 6.65 |
| I-A | 144.61 | 144.39–144.82 | 1.833× | 6.70 | 7.48 |
| T-A | 144.75 | 144.53–145.10 | 1.835× | 6.67 | 7.46 |

The 102.53 ms ceiling requires reducing either V2 call time by approximately 29%. Allocated memory rose by 12.4% for I-A and 11.9% for T-A. The nearly identical I-A/T-A times place the measured cost in work shared by the V2 routes. This fixture does not attribute the overhead to individual operations. [Runtime and memory figure](runtime-and-memory.svg) · [Numerical summary](metrics.json)

The native worker recorded 13.14 seconds before shutdown. All 57 benchmark calls completed, accounting for 4,669,440 final sample slots. The frozen code places the total between 74 and 132 native calls and 4,965,920 and 5,977,440 final sample slots. The lower bound includes the calls required to reach the first possible failing branch. The upper bound is the frozen complete probe. The exact counter was assigned only on successful return from the panel, and the receipt has no final work count or complete-probe GPU peak.

## Derivative witness and research decision

The normal derivative witness compares two RGB functions. Its finite differences use the diffuse table entries at the positive and negative normal offsets. Its autograd call rotates the normal while holding the diffuse table entry constant. The existing independent table has nonzero normal derivatives. The first-axis maximum absolute linear diffuse variation per radian is .02344, .02243 and .02916 under L0, L1 and L2 respectively, before compositing or sRGB conversion. This confirms an unequal input derivative in the replay check. The saved evidence cannot determine whether the normal or depth bound triggered the assertion, or how much the diffuse term contributed to the measured failure. The failure remains in force.

Keep V2 as the strongest fitted-light development encoding. Native transfer and early geometry benefit remain unresolved. Before another GPU proposal, align the derivative witness inputs and record per-case residuals before assertions. Investigate the shared V2 render/backward cost while preserving the frozen weights and 144 channels. A derivative-only repair would leave the measured timing blocker. The historical 150k deformation and original 300k results remain contextual evidence, and the 512 reserved physical-accuracy cells remain unopened.
