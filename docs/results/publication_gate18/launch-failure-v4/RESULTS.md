# Cat Gate 18 v4 stopped at native radiance compatibility

**BLOCKED at native admission.** Final-Chart passed the archived-reference handoff and verified its initial-state fingerprint. It stopped after 32 compatibility forwards, with zero optimizer updates and no checkpoints. The host recorded exit 1 and an absent container. Final-Ambient, K1 and held rendering did not start. The v4 failure and its original receipt remain in the evidence directory. [Hash-bound file replay](replay.json)

The file-only replay matched all 24 camera-58 pixels and both RGB reference arrays exactly to the admitted v2 reference. It reproduced every gate statistic. The pooled RGB difference was .004053 against a limit of .019481. The pooled empirical standard error was .001772 against a precision limit of .017263. The two channel-level failures were both at raster row 100, column 57, zero-based.

| Channel | Native mean minus fine reference | Empirical SE | Fine minus coarse reference | Allowed absolute difference |
| --- | ---: | ---: | ---: | ---: |
| Red | +.0014025 | .00000962 | +.00000038 | .0010657 |
| Green | +.0020889 | .00001325 | +.00000057 | .0010877 |
| Blue | +.0009916 | .00000803 | +.00000026 | .0010560 |

About 99.9% of the independent reference RGB at that pixel is diffuse. The current compatibility loop varies the specular tape while using the same 512 cosine-weighted diffuse directions in every draw. Its standard error therefore misses the discrepancy a fixed diffuse direction set can introduce around visibility transitions. The archived native capture contains total RGB only. The source and saved arrays motivate this explanation but cannot establish which native component produced the discrepancy or exclude a visibility or estimator mismatch. The close coarse/fine agreement constrains the observed grid-resolution difference at this pixel. [Compatibility loop](../../../../experiments/donut_material_recovery_v1.py#L346) · [Diffuse sampler](../../../../scientific_variants/material_a_v1.py#L133)

## Smallest discriminating follow-up

Use one separately authorized, diagnostic-only native replay on the original 24-pixel panel. Keep its full support and the original reference, illumination, BVH, shader inputs and thresholds. Repeat the original 32 draws with diffuse and specular outputs saved separately. Repeat the same 32 specular tapes with only the existing randomized diffuse azimuth enabled inside the diagnostic. Verify that the first set reproduces the archived total RGB and that the intervention preserves the specular samples and output. Compare both components with the saved independent references and compute the original gate on both total-RGB captures. Retain any unresolved discrepancy.

This needs 64 native shader calls and at most 2,359,296 shadow-ray slots. It needs zero optimizer updates, checkpoint loads, camera decodes, new primary rays or reference integrations. If the fixed diffuse term explains the excess and the rotated audit passes, the evidence would support a separately versioned admission measurement that covers diffuse sampling uncertainty. If the discrepancy persists, compare incident visibility and analytic light on identical sampled rays before considering a change. The v4 failure remains recorded in either case.
