# V3 CPU validation and replay readiness

The corrected fixed HDR lookup was exercised in the pinned Python 3.8.10 and Torch 1.8.1+cu111 image with CUDA inaccessible. The input included 786,432 archived incident directions from the V2 authored witness, 32,768 seeded uniform sphere directions and seven explicit pole and seam directions. The FP64 reference was the independent NumPy lookup evaluated at the exact promoted FP32 inputs.

| Directions | Relative L2 versus V2 FP32 | Max absolute versus V2 FP32 | Relative L2 versus FP64 reference | Max absolute versus FP64 reference |
|---|---:|---:|---:|---:|
| Archived incident rays | 1.71e-5 | .007366 | 2.50e-8 | 6.48e-6 |
| Uniform sphere | 1.41e-5 | .003807 | 2.43e-8 | 3.71e-6 |
| Pole and seam | 1.41e-6 | 3.87e-7 | 2.98e-8 | 6.93e-9 |

The maximum old-to-new absolute change occurred within the high-dynamic-range test inventory. The corrected forward path agrees with the independent FP64 evaluation within 6.48e-6 absolute across that inventory. Scalar finite differences of the independent FP64 lookup agreed with native autograd at six non-pole directions, including near-pole directions and the periodic seam, with maximum scaled error 2.47e-8. Both exact poles returned finite values and zero adjoints under the canonical convention. The pinned synthetic witness reproduced the original nonfinite adjoints at FP32 rounded poles and returned finite adjoints with the correction. [Pinned CPU output](pinned-cpu-checks.txt)

All 26 focused and related tests passed. They exercise the unchanged full optimizer loop fingerprints, the bounded replay dispatch, prefix logic, read-only mounts, archived dataset reuse, original and corrected adjoint observation, and the forward and finite-difference cases. V2 target copies retain the original numeric hashes. V3 added no GPU work during preparation. The actual failing native lookup and successful corrected update 116 are mandatory verification steps in the proposed run. [Execution protocol](../../../protocols/SPHERE_STAGE2_IDENTIFIABILITY_V3.md)
