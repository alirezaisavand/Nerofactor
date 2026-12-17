# Sphere V2 continuation reached 300k in both arms

**Decision: FIX AND PROCEED.** Both native histories, replay admission, paired sampling audit and all endpoint captures completed. The CPU verifier exited with code 1 before geometry scoring because its generated held-view loop assigned to a variable named `b`, shadowing the phase configuration used earlier in the function. Host exit was also 1. All eight native phase containers were removed. The archived run is unchanged. [Native summary and artifact hashes](native-summary.json) · [CPU scoring recovery freeze](../../../protocols/SPHERE_V2_NATIVE_CONTINUATION_CPU_SCORING_V1.md)

## Restoration and sampling

Each arm independently reproduced its successor update twice, and each live continuation passed the comparison on its first update. Restored model and Adam fingerprints, ray order and cursor, per-arm RNG, the learning rate of .0004732461, and post-update witnesses passed. The replay demonstrates reproducible restoration in the recorded environment. Equivalence to an uninterrupted run remains untested.

All 152,753 successor ray batches through update 202,753 matched. Ray hashes differed on all 97,247 batches from update 202,754 to 300k after the native reshuffle. CUDA RNG hashes matched for all 250,000 suffix updates. CPU hashes differed throughout. In the first eight observed occlusion permutations per arm, each call advanced CPU RNG and left CUDA RNG unchanged. The first call had population 6,411 in I-A and 6,367 in T-A. These observations show that a model-dependent native call advances CPU RNG. They cannot identify the first divergent call in the archived prefix. Cross-arm ray exposures are exactly paired at 150k and diverge in the latter part of the 300k comparison.

## Training and latent appearance

| Quantity | I-A | T-A |
|---|---:|---:|
| Training wall time | 7.72 h | 7.72 h |
| Peak CUDA allocation | 6.70 GiB | 6.70 GiB |
| Validation PSNR at 150k | 29.74 dB | 30.02 dB |
| Validation PSNR at 300k | 28.87 dB | 28.39 dB |
| Validation PSNR peak during continuation | 31.75 dB at 60k | 32.69 dB at 85k |
| Median latent width ratio at 150k | 1.00 | 10.07 |
| Median latent width ratio at 300k | 1.00 | 11.08 |
| Latent width ratio p95 at 300k | 1.00 | 13.26 |

The host elapsed time was 15 h 35 min. Each arm added 250,000 updates, 128 million training rays, 20.48 billion final training sample slots and 50 validations. Both 150k and 300k captures retain official and common-policy meshes, numeric fields, vertexwise eigenvalues, principal directions and saved camera-5 renders. Each arm's extraction phase took approximately 109 seconds. The ray audit passed independently of geometry scoring.

The isotropic arm's ratios are one and orientation is ineligible by design. All 223,774 and 225,309 T-A mesh vertices respectively at 150k and 300k passed the frozen orientation-eligibility rule. These summaries weight vertices equally. The widths and directions describe the Stage-I appearance field. Their relation to physical material, spatial residuals and surface error remains unestablished. [Validation and latent ratio figure](validation-and-latent-ratios.png)

The 50k pilot decision remains promising. The 150k/300k geometry trajectories, matched historical comparison, localized inward deformation, spatial associations and frozen 300k decision await a single CPU-only scoring recovery. The captured tensors and photometric trajectory do not establish geometry quality. Prioritize completing that comparison before deciding whether independent validation is warranted.
