# Sphere Stage-II material–illumination identifiability

The verified Sphere downstream comparison found median relative Q near .600 for both receiving meshes, with median widths about 1.000 and .040 against authored scales .79057 and .07906. T-A improved fixed-material transport and orientation, while recovered rotated-HDR RGB RMSE increased from .03209 to .03400. The prior runs jointly fit a directional light to full-scene Cycles targets. This diagnostic holds geometry and fitting support fixed to test the role of learned illumination and transport mismatch. [Verified held report](../results/anisotropic_geometry/stage2-held-hdr-continuation-v1/execution/REPORT.md)

| Arm | Fitting observations | Optimized illumination |
|---|---|---|
| B-K | Authored Beckmann, independently integrated direct HDR | Fixed original HDR |
| B-L | Same Beckmann array | Original directional MLP, zero indirect |
| C-K | Archived original scene-linear Cycles | Fixed original HDR, a deliberate transport-mismatch control |
| C-L | Same Cycles array | Original directional MLP, zero indirect |

B-K tests whether the accepted recipe can recover the authored *numeric* parameter tuple under matched direct physics. B-L versus B-K measures the effect of freeing the light under those same targets. C-K versus B-K measures the combined effect of switching to Cycles while the fitting light is fixed. C-L versus C-K measures the effect of freeing the light under mismatch. Report both effects of switching observations and the difference between the two learned-light effects. C-L has new Oracle support and a smaller panel than the completed downstream history. The original history remains contextual.

## Support and reproducibility before optimization

Use the authenticated evaluated Oracle mesh and the archived 270² point-sampled scene-linear acquisition, with native pixel centers at `(4row+1, 4col+1)` on the 1080² raster. Deterministically select 32 observations from the existing 32² lattice on each of 89 fitting cameras and validation camera 5. Require a positive-facing hit and defined authored tangent. Sample eight row-major quantiles from each incidence band split at .35, .65 and .85 where available, then redistribute any unfilled quota in band order. No selection uses radiance, material error, model prediction or optimization results. The sealed fitting panel contains 2,848 points, 712 in each incidence band. Use all ten archived held cameras and their 2,800 Oracle-facing, tangent-qualified pixels. Report common Cycles foreground explicitly as well as available support and exclusions. Sparse validation rasters carry placeholders outside the selected support. Full-raster metrics emitted by the inherited native writer are not full-image evaluation here.

Interpret the archived authored GGX width scalars as Beckmann widths to define the synthetic matched target only. Use the original azimuth-derived tangent, linear base color and metallicity .9. The pointwise D9 inverse projects the inverse-bounded local tensor into the existing six world-coordinate logits after subtracting the D9 start tensor. Require reconstruction of the chart covariance to 1e-6 in FP32 logits. This checks realizability at the material head output, without assuming that the spatial network or optimizer will reach the field.

1. Integrate the authored states on a geometry-defined 24-point fitting witness across cameras 1, 26, 51 and 75. Reuse the four-proposal nested HDR/Beckmann integration, two independent scrambles, full visibility policy and .003 absolute and .002 relative convergence thresholds. On the most grazing witness, compare the accepted estimate to successive texture-aligned grids at heights 2,048, 4,096 and at most 8,192.
2. Run exactly 32 native compatibility draws, retaining separated diffuse/specular/total and incident-direction witnesses. Use randomized diffuse azimuth and the accepted .001 absolute/.02 relative compatibility rule with empirical SE, numerical proxy and precision requirement for total RGB. Report the component results separately. Finite-sample native error and deterministic integration resolution are distinct. Preserve every failure and stop before fitting.
3. Integrate matched perturbations of log-major and log-minor widths (±.10), the tangent director (±10°), linear red and blue (±.05 and ±.025), green (+.05 from its zero boundary), and metallicity (±.04). Use the same base scrambles for the paired response. Require each total-RGB contrast norm to exceed three times the maximum of adjacent-level and half-scramble difference proxies, with an absolute floor of 1e-8. Report diffuse and specular response, the seven-column singular spectrum, normalized spectrum and proxy-resolved directions. These local finite differences establish observable perturbations on the witness. They are neither an identifiability proof nor confidence intervals.
4. Independently integrate the single shared Beckmann fitting and validation target inventory. File-only verification replays every saved suffix and the pretraining gates. Only then assemble the two immutable fitter datasets on identical geometry and pixel IDs. Fitters receive their own RGB target, Oracle geometry, initial identities and scalar compatibility admission. Only the fixed arms have access to the HDR raster. No fitter sees material truth, component arrays, the other target set, held data or previous endpoints.

## Matched optimization and evaluation

Each arm uses the original Final-Ambient recipe, seed 6033, accepted weak tensor start, original material/light initialization, optimizer schedule with 100k horizon, all original legacy priors and diffuse-white .01. Keep 10,000 updates, 512 samples per update, 5,120,000 exposures, original proposal tapes and 2k validation/checkpoint cadence. The smaller shared pool repeats fitting observations more often than the downstream histories. Preserve the native epoch-tail drop and verify actual permutations and proposal ledgers across arms. A fixed-HDR arm uses the same directional dispatch boundary with the authenticated HDR lookup and no directional light parameters in Adam. Diffuse-white remains in the objective with zero material gradient under fixed lighting. Learned arms use the unmodified optimization loop. All arms reuse the same physical initializer and pair-admission checks. Only 20 newly emitted owned CPU checkpoint roundtrips are within scope. Held evaluation reloads numeric weights without deserializing checkpoints.

Run the same independent HDR/Beckmann integrator on each recovered field under its fitted light, known original HDR and reserved +90° rotated HDR. The fitted and original routes coincide by definition for the two fixed-light arms. Reuse the verified authored Oracle held captures for HDR component targets. Compare against archived original/rotated full-scene Cycles on common foreground as a separate cross-model metric. Sum residual squares and target norms before computing pooled RMSE and relative L2. Retain per-camera and component scores. Report diffuse/specular residual cross terms, and material–light interactions along the authored → recovered at fixed HDR → recovered under fitted light substitution. For the Cycles comparison, include the extra Cycles-to-direct-Beckmann residual and its interactions. Gain alignment is evaluation-only, with one solid-angle-weighted global scalar.

Report relative Q median/p95/p99, sorted widths and signed biases, width ratio, normalized gap, separate and joint saturation (major ≥ .995, minor ≤ .045), individual and all-arm common-eligible orientation (gap ≥ .1), base-color and metallicity biases. Use the fixed validation panel for trajectories at initialization and every 2k. Report raw and gain-aligned illumination error, scale, mean RGB and actual optimizer and integration work. Prioritize held original and novel-light errors alongside physical parameter recovery.

Interpret a large B-L degradation with a sound B-K control as evidence for ambiguity under the accepted learned illumination recipe. Interpret deterioration in C-K versus a sound B-K as evidence for combined transport mismatch. Either can coexist or interact. Persistent saturation in B-K means this experiment cannot attribute the failure to either cause alone. Consider panel conditioning, native estimator noise and the unchanged priors or optimizer before redesigning the physical model. This is a single-scene, fixed-seed diagnostic.

## Fixed-material forward diagnostic from saved data

The archived Cycles passes supply separately reconstructed diffuse and glossy indirect contributions. On 2,800 common held points the indirect RGB RMS is 6.45e-6 under original light and 3.16e-6 under rotated light. Direct Cycles minus direct Beckmann HDR-only RGB RMSE is .18423 and .17539, respectively. The saved pass-closure RMSE is .00426 and .00418. These estimates isolate saved indirect transport and track the closure residual explicitly. Direct Cycles includes the finite emitter and uses a different BRDF. No existing per-source direct pass isolates those effects, so the remainder cannot separate BRDF family from finite-source transport. No new BRDF implementation or extra transport render is in this freeze. [Authenticated pass measurements](../results/anisotropic_geometry/stage2-identifiability-v1/archived-transport.json)

## Bounded execution and approval

- Freeze `docs/protocols/SPHERE_STAGE2_IDENTIFIABILITY_V1.freeze.json`
- Output `/home/isavand/paper/evidence/sphere-stage2-identifiability-v1-883adca880d9472eb4d9f4ac0ba4831c`
- Launcher `experiments/run_sphere_stage2_identifiability.sh`
- Phase order pretraining references and native witness, file-only admission, B-K, B-L, C-K, C-L, independent held, file-only scoring and figures. Each training history is verified before the next. Each native worker has a private output and read-only inputs.
- Pretraining cap 6B independent direction slots, 6B light slots and 1,179,648 native compatibility shadow slots. The initial mixture fits at most 3,216 sample-field pairs including the perturbations, with approximately 422M mixture directions plus the aligned witness. The shared held cap is 24B independent direction slots and 72B light-direction slots, with 11,200 receiving material predictions. There are 31,467,012,096 native training/validation shadow slots across four arms including initial parity.
- A100 GPU 0 in the accepted image, four CPUs, 64 GiB host RAM without swap, .25 CUDA fraction, 128 PIDs and 2 GiB shared memory. Host watchdogs are 7,200 s for references, 9,000 s per arm, 28,800 s for held, and 81,000 s for the batch with 30 s kill grace. File-only stages are capped at 1,200 s for reference admission, 600 s per training verification and 3,600 s for reporting. Phase and batch output caps are 8 and 36 GiB.
- Estimate 1.5–3 GPU hours if integration refinement is comparable to the last verified run. Prior two-arm training took approximately 16 min per arm. The fixed-HDR path and adversarial refinement have no new runtime measurement yet. A numerical or work-cap failure stops the batch. No automatic retries or extra variants.

After separate authorization of the exact clean preparation commit and freeze, generate the authorization from that checkout and invoke the launcher from an independently persistent tmux server.

```bash
export SPHERE_STAGE2_IDENTIFIABILITY_AUTH=/home/isavand/paper/evidence/sphere-stage2-identifiability-v1-authorization.json
/home/isavand/farima/bin/python3 -B - <<'PY'
import os
from pathlib import Path
import subprocess
from experiments import sphere_stage2_identifiability as p
from experiments.run_sphere_stage2_identifiability import frozen
freeze = p.ROOT/p.FREEZE
digest = p.g.digest(freeze)
commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
p.g.write(Path(os.environ['SPHERE_STAGE2_IDENTIFIABILITY_AUTH']),p.authorization(frozen(freeze,digest),commit,digest))
PY
bash experiments/run_sphere_stage2_identifiability.sh
```

Preserve all Sphere and Smoothcylinder results. Temporary early orientation-only StableNormal supervision on Smoothcylinder remains a separate high-priority follow-up, with authenticated held-cap depth and orientation scored separately.
