# Smoothcylinder native histories completed, geometry evaluation pending

**FIX AND PROCEED.** The authorized T-A-first batch at source `e1117224faa3538444ee1f45954b47005f460c88`, freeze `ae3de137e807d2c88a39976e293f9f06bb14b54d81056cc89a9f60c7908173d0` completed both 300k histories. T-A used 144 features and N-A used 72. Both native training exits were zero and both containers were removed. The host and pair exits were 1. The pair verifier raised a recursion error at the inherited context binding before either endpoint extraction began. No geometry scores exist for this batch yet. [Original failure](original-pair-console.txt) · [Original authorization](original-authorization.json)

The separate [offline training admission](offline-training-admission.json) validates both original authorization and freeze identities, all original native training-receipt invariants, artifact and checkpoint hashes, full ray-order journals and compact validation/stability histories. It applies the corrected context binding. The original failed pair and host records remain intact. No checkpoint deserialization or new neural work occurred. Both histories retained their originally committed 1k, 50k, 150k and 300k endpoint checkpoints.

## Training and matched sampling

| Quantity | N-A | T-A |
|---|---:|---:|
| Updates | 300,000 | 300,000 |
| Training rays | 153,600,000 | 153,600,000 |
| Final training sample slots | 24,576,000,000 | 24,576,000,000 |
| Validation rays | 4,374,000 | 4,374,000 |
| Validation calls | 60 | 60 |
| Native checkpoint lifecycle reads | 1 | 1 |
| Training wall time | 8.31 h | 9.16 h |
| Peak GPU allocation | 7.40 GiB | 7.84 GiB |
| Validation PSNR at 50k | 20.69 dB | 21.57 dB |
| Validation PSNR at 150k | 20.60 dB | 21.50 dB |
| Validation PSNR at 300k | 20.69 dB | 21.75 dB |
| Peak validation PSNR | 21.41 dB at 80k | 22.06 dB at 40k |

T-A takes 10.3% more native training time. Its final validation PSNR improves by 1.06 dB. These are original native full-raster validation metrics on camera 5, including the scene background. They cannot establish a surface-accuracy or localized geometry improvement. [Validation trajectories](validation-trajectories.webp) · [Authenticated original RGB and rendered-normal previews](validation-preview-comparison.webp)

The common initial geometry state SHA-256 is `421d7466295876a1d6041b2f1f46f1a694f25a8c2e4169bbc8dd36c765ae2ac0` in both arms. Full model hashes differ with the appearance representations. The actual main ray streams match through absolute update 202,753. They differ in all 97,247 subsequent batches after the native shuffle. CUDA RNG fingerprints match throughout. CPU RNG fingerprints differ from update 20,002 on 279,999 updates, consistent with the earlier Sphere observation. The 50k and 150k comparisons retain exact main-ray pairing. Later comparisons use the realized native sampling streams. The first-1k inner stability hinge was active in 14 N-A and 36 T-A iterations, with denominator activation in 12 and 34 respectively. These local traces do not establish a causal explanation for eventual shape.

## Remaining work

Both 300k endpoints and the 50k/150k checkpoints are admitted for the original extraction/evaluation design. The new completion protocol authorizes only the previously unstarted native endpoint reads and extraction phases, followed by held geometry scoring. It binds historical training identities separately from the new evaluation identity, preserves the original paired scientific criterion, and checks both original and completion receipts. No remaining training work is proposed.

The primary geometry decision and comparative depth, qualified normal, silhouette, topology and sidewall/cap/rim results remain pending. Complete those before interpreting Smoothcylinder transfer. Sphere Stage-II remains a separate priority. [Exact remaining-work proposal](../../../protocols/SMOOTHCYLINDER_NATIVE_TRANSFER_COMPLETION_V1.md)
