# Sphere B-K fixed-field roughness mechanism V1

This diagnostic follows the complete [Sphere factorial](../results/anisotropic_geometry/stage2-identifiability-v3/held-finish-execution/RESULTS.md) and [B-K trajectory review](../results/anisotropic_geometry/stage2-identifiability-v3/held-finish-preparation/B_K_SATURATION.md). Major roughness approached its upper bound between the 2k and 4k validation exports despite model-matched Beckmann targets and known HDR. The experiment conditions on each saved material state and measures the local photometric loss in physical major roughness.

## Frozen fields and perturbations

Authenticate the 32 camera-5 observations, B-K numeric validation exports at 2k and 4k, oracle mesh, FP32 fitting target values and known HDR. Recover the principal widths and director from the saved world tensor in its tangent plane. Hold geometry, the director, minor width, base color and metallicity fixed at each archived point. Reconstruct each local tensor with the existing chart assembly and bypass material-network inference.

Use absolute physical major-width offsets `[-.02,-.01,0,.01,.02]` at 2k and `[0,-.01,-.02,-.03,-.04]` at 4k. The base values are strictly interior and the stencils preserve ordered physical widths on all 32 points. Estimate an increasing-width slope with central differences at 2k and second-order inward differences at 4k, at both .01 and .02 step size. Retain the five-point loss curves. A negative slope favors increasing width. The finite increments expose sensitivity to local curvature or discontinuities.

## Paired measurements and interpretation

Use the accepted RGB Charbonnier function `sqrt(sum_channels((rgb-target)^2)+.001)`. The independent route uses the accepted visibility and four-proposal HDR/Beckmann mixture with both original scrambled Sobol streams and shared seeds across widths. Converge each perturbed state on the original 32-ray panel. For this derivative diagnostic, require .0005 maximum absolute and .001 pooled relative L2 agreement across the existing replicate and refinement checks, up to level 21. Replay the entire suffix ledger file-only. Compute both physical slopes from the converged radiance and report a separate numerical proxy from their variation across coarse and fine scrambles. Independent signs require both stencil estimates to clear three times their respective numerical proxies in the same direction.

Use 1,024 paired native draws for each endpoint. Across all five widths in a draw, reset the original training-path diffuse azimuth RNG and the explicit Gaussian generator to the same deterministic seed pair. Preserve the diffuse radial strata and the same 512 diffuse and 1,024 specular samples per point. Use the corrected fixed-HDR callback and native sampler with its training sampling flag. Verify identical diffuse RGB across widths for each paired draw. Compute the physical-width AD at the unperturbed base from the actual native Charbonnier backward pass. Hold the shader parameters frozen. Radiance, derivatives and read-only receipts are numeric files.

Report three loss curves and their signed finite differences for each point and pooled across the panel:

- Charbonnier of independently converged radiance.
- Expected Charbonnier of individual native stochastic renders.
- Charbonnier of averaged native stochastic radiance.

The second minus the third measures the nonlinear finite-sample loss effect. The third minus the first measures the native forward-radiometry discrepancy at the measured precision. Compare per-draw AD against paired FD of the second objective. The AD/FD contrast can include finite-stencil curvature and visibility-boundary effects because the native backward differentiates its current sampled path. Rendered finite differences can cross a visibility or sample-support boundary. Report both step sizes. Use a paired delete-block jackknife over sixteen prespecified 64-seed blocks, with descriptive 95% intervals for native estimates and paired contrasts. Pool inside each resample to retain cross-ray correlations. The intervals concern tape uncertainty under fixed fields and cameras. Retain unresolved signs if uncertainty or stencil sensitivity warrants it.

Recover the local pre-bound eigenvalue from the physical width and evaluate the exact scalar D9 map derivative. Report the physical AD and its product with that derivative to show fixed-eigenbasis attenuation. The local derivative is one component of the network gradient and optimizer update. This diagnostic conditions on two archived fields and isolates photometric mechanisms.

The report prioritizes a multi-draw radiance-average objective if the nonlinear sampling contrast explains an outward-only native preference. A forward gap motivates an identical-direction visibility and estimator comparison. A shared inward slope with a compressed bound motivates testing physical-coordinate conditioning, conditional on AD/FD agreement. A shared outward slope motivates a fixed-field scalar-coupling or support test. Conflicting evidence leaves the corresponding mechanism unresolved.

## Execution envelope

The pending batch has zero optimizer updates and zero checkpoint deserializations. It performs ten independently converged integrals with at most 4 billion new direction, visibility and light slots each. It permits 10,240 native shader calls, 503,316,480 native shadow slots and 2,048 physical-width backward sweeps. Use GPU 0 on the accepted A100 image with four CPU cores, 64 GiB RAM without swap, .25 CUDA allocator fraction and up to 512 MiB numeric outputs. The native, verification and overall watchdogs are 5,400, 1,200 and 6,800 seconds with 30 s host kill grace. A convergence, numerical or resource failure stops the batch and preserves partial evidence. The actual runtime depends on refinement and backward cost.

- Protocol `sphere-bk-width-mechanism-v1`
- Freeze `docs/protocols/SPHERE_BK_WIDTH_MECHANISM_V1.freeze.json`
- Fresh output `/home/isavand/paper/evidence/sphere-bk-width-mechanism-v1-c30105d0d22c47c39f79e6279f8733c4`
- Launcher `experiments/run_sphere_bk_width_mechanism.sh`

After separate approval of the exact clean commit and freeze, generate authorization from that checkout and invoke the launcher from persistent tmux.

```bash
export SPHERE_BK_WIDTH_AUTH=/home/isavand/paper/evidence/sphere-bk-width-mechanism-v1-authorization.json
/home/isavand/farima/bin/python3 -B - <<'PY'
import os
from pathlib import Path
import subprocess
from experiments import sphere_bk_width_mechanism as p
freeze = p.ROOT/p.FREEZE
digest = p.g.digest(freeze)
commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
p.g.write(Path(os.environ['SPHERE_BK_WIDTH_AUTH']),
          p.authorization(p.frozen(freeze,digest),commit,digest))
PY
bash experiments/run_sphere_bk_width_mechanism.sh
```

The archived input checks and synthetic end-to-end verifier passed, including all 11 focused and related CPU tests. The pinned 3.8.10 / Torch 1.8.1 runtime validated the paired dispatch fixture, the accepted Charbonnier arithmetic, both stencil formulas, the bounded derivative and block uncertainty. The preparation consumed zero GPU work. [Pinned CPU validation](../results/anisotropic_geometry/stage2-identifiability-v3/bk-width-preparation/pinned-cpu-checks.txt)
