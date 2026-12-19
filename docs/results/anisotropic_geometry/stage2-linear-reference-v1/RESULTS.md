# Sphere scene-linear prerequisite results

**Decision: PROCEED to the matched Stage-II execution proposal.** The CPU prerequisite and subsequent file-only audit completed successfully. Both authenticated geometry histories and the frozen V2 method are preserved.

## Capture and component admission

All 116 prescribed renders completed, comprising 100 original-light images, ten rotated-light held images and six precision repeats. The rendering time summed to 6,631.16 s (1.84 h). The original lifecycle took 6,750.62 s, and the separate file-only audit and staging took 98.10 s. The capture and receiving tree occupies 5.76 GB, and the audit and staged worker tree occupy 0.61 GB. The receiving ray inventory was exactly 14,580,000 primary rays. No additional render calls, primary rays, optimizer updates, GPU executions or checkpoint loads occurred during the file-only continuation.

- All 100 original-light PNGs agree pixel-for-pixel with the archived anisotropic images (maximum RMS 0 codes). Scene-linear combined EXRs supply the material targets directly.
- Maximum component-closure relative L2 is 1.910% on full rasters and 1.977% on foreground support. All 116 captures pass the frozen 2% criterion. The denoised component decomposition is admitted with the measured repeat uncertainty.
- Across the six precision repeats, foreground relative L2 ranges from 0.711% to 1.337% for combined RGB, 7.319% to 9.997% for diffuse and 2.509% to 2.914% for specular. The relatively small diffuse contribution has a larger relative sampling uncertainty. This matters when interpreting small differences between reconstructed components.
- The prescribed +90-degree HDR rotation beats the wrong-rotation control for every rotated held camera. The authenticated capture source also rotates the finite-radius point light with the environment. The HDR comparison uses actual pixel-center directions and accounts for the distinction between center sampling and pixel integration.
- On the ten held depth/normal witnesses (639 sampled unit-normal foreground observations per camera), axial depth divided by two agrees with the authenticated Sphere radius to radial absolute p95 at most .000242 scene units. Signed radial normal p95 is at most .0402 degrees. Range-depth interpretation gives radial p95 approximately .0158, supporting the axial convention.

[Representative original and rotated held images](held-recapture.png). The original RGB identity, component metrics, repeat diagnostics and numeric depth witnesses are in [reference verification](reference-verification.json) and the [radiometric audit](radiometric-audit.json).

## Receiving observations

The shared 270-square raster uses original row and column indices `4j+1`. The 89/1/10 split and all positive-facing reconstructed observations remain fixed. No oracle correspondence filter participates in optimization.

| Support | N-A | T-A |
|---|---:|---:|
| Fitting observations | 1,885,970 | 1,887,694 |
| Fitting common receiving support | 1,885,105 | 1,885,105 |
| Fitting excess | 968 | 868 |
| Fitting reference foreground missed | 2,500 | 676 |
| Validation observations | 21,191 | 21,199 |
| Held positive-facing observations | 211,827 | 212,058 |
| Held excess | 145 | 68 |
| Held reference foreground missed | 405 | 97 |

There are 1,887,502 fitting and 212,087 held reference foreground pixels. N-A has no excluded nonpositive-facing or undefined-orientation hits; T-A has one nonpositive-facing fitting hit and no undefined-orientation hits. Neither inventory required negative-radiance clamping. The missing and excess counts here refer to image support, and do not establish physical correspondence. See the [per-view receiving audit](receiving-audit.json) and [complete hashed inventories](receiving-inventory.json).

## Matched Stage-II proposal

The pair uses identical fresh Final-Ambient-Joint initialization, native estimator, Adam and 100k learning-rate horizon, diffuse-white .01 and exactly 10k updates. Each arm uses 512 observations per update and five fresh owned checkpoint roundtrips. The two receiving meshes and the resulting fitting inventories are the experimental differences. No Stage-I material values enter either initialization. Both independent synthetic compatibility measurements must pass before fitting starts. The actual staged-input preflight verified source fingerprints, generated optimizer AST, file identities, input isolation, exact plan reconstruction and the fresh output path on CPU. Native compatibility remains an execution-time gate.

| Arm | Training exposures | Native shader calls | Native shadow slots | Independent held shadow ceiling |
|---|---:|---:|---:|---:|
| N-A | 5,120,000 | 12,018 | 9,426,763,776 | 1,589,248,000 |
| T-A | 5,120,000 | 12,018 | 9,427,353,600 | 1,588,592,640 |

The separate shared Oracle control has a ceiling of 10,240 primary rays and 4,026,531,840 independent shadow directions. Per-arm compatibility uses 32 native shader calls and 1,179,648 shadow slots. The other integration and resource ceilings are in the freeze. The proposed whole-batch watchdog is 72,000 s, with 30 s kill grace, and the prior cost estimate is 5–9 GPU hours.

The fixed-material control isolates receiving geometry under the common parameter-equivalent Beckmann material and original/rotated HDR-only direct lighting. The original Cycles references include a finite-radius point source, MULTI_GGX and indirect transport. Report these cross-model residuals separately. The authored GGX parameters support qualified physical comparisons, and the learned-light comparison retains the mismatch between the directional model and the full scene. The repeat results qualify the precision of component-level conclusions.

- Protocol: `sphere-stage2-ambient-joint-pair-v1`
- Freeze SHA-256: `0b33d9e817d8e4fba8abba92f54949531ee38dcde8d33dd29abc93a80bf4a6fb`
- Reference audit seal SHA-256: `0116286ee87bad619f9a5b1c48791f32a3d700437a49cce3b1d8a896ca55cff1`
- Fresh output: `/home/isavand/paper/evidence/sphere-stage2-ambient-joint-pair-v1-619bd5b90bdb4df89fdfebd19a0bf441`

[Exact protocol and authorization procedure](../../../protocols/SPHERE_STAGE2_AMBIENT_JOINT_PAIR_V1.md). Stage-II optimization awaits separate approval.

The initial execution proposal above is preserved as reviewed. Use the corrected freeze in the [native compatibility revision](native-preflight/REPORT.md) for subsequent approval.
