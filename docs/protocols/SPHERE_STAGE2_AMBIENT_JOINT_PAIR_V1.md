# Matched Sphere Stage-II material and illumination recovery

This protocol uses the admitted scene-linear capture and both authenticated 300k receiving meshes. The freeze is generated exclusively from the completed CPU reference seal and geometry observation inventories by `experiments/finish_sphere_stage2_reference.py`. The source acquisition and native training evidence have their original identities. N-A denotes the authenticated anisotropic original NeRO history archived as N-I; T-A denotes the frozen V2 tensor geometry endpoint.

## Native compatibility revision

The reviewed prerequisite and scientific plan remain accepted. In the pinned image, Python 3.8.10 lacks `ast.unparse`. The actual generated training boundary reproduced this failure. The optimizer-loop check now uses structural AST comparison, preserving the complete generated trainer and its SHA-256 `a0a252b6714fb737366ecad3f647cbfef14598e960ce681bbb32855f5328adff`.

The corrected execution freeze SHA-256 is `e98f7ef9548a1357eaf46d14f13f7392985c6b07b17b973e91a9524a6410c958`. The original proposal at reviewed commit `ab7ad4257ab95920b3d63b84becbf19400684a67` had freeze SHA-256 `0b33d9e817d8e4fba8abba92f54949531ee38dcde8d33dd29abc93a80bf4a6fb`. Only the adapter and its focused test source fingerprints changed. The output directory remains fresh. Both actual worker entry points, native dependency imports and all corrected source identities passed CPU-only preflight in the frozen image. See the [native preflight evidence](../results/anisotropic_geometry/stage2-linear-reference-v1/native-preflight/REPORT.md). Exact approval must use the corrected freeze.

## Scientific comparison

Train two fresh Final-Ambient-Joint fields with the Gate 23 recipe, seed 6033, 512 observations per update, exactly 10k updates and the original 100k material learning-rate horizon. Diffuse-white remains .01. Geometry and per-arm positive-facing fitting support differ. Both fits use the same scene-linear Rec.709 RGB raster, split and ordering rules. The common initialization anchors, optimizer-loop AST, proposals, and learned directional zero-indirect light dispatch are preserved. There are five distinct fresh owned checkpoint roundtrips per history. No Stage-I material parameters are used. Validation uses camera 5 every 2k, including step 0. Keep all excess and unmatched valid observations in the fitting pool.

Use the existing randomized diffuse admission on one synthetic fixed-material, evenly spaced 24-point panel per geometry before either history starts. Preserve the original .001 absolute and .02 relative compatibility thresholds and precision requirement. The fitting worker receives its RGB/geometry root, fresh writable output, and two scalar gate JSONs. All truth numeric arrays and held data are isolated. Numeric endpoint weights, authenticated against the native final state, support isolated held prediction without an additional checkpoint read.

Independent evaluation uses the original 32×32 held panel for each of ten cameras. Reuse the accepted component quadrature, visibility backend and aggregate 128-point refinement cap per held integration. The five direct-only routes use recovered material under estimated, original HDR and rotated HDR, and the same fixed parameter-equivalent Beckmann material under the two HDRs. Direct fixed-material Oracle captures are shared once between arms. Physical truth comparisons require a positive-facing source/receiver correspondence within .02 scene units (about 2.3% of the authenticated Sphere diameter), eligible tangent construction and common support. No physical label is assigned to undefined correspondences. The authored GGX widths and azimuth-based axis define parameter-equivalent diagnostics. Physical discrepancies include the GGX/Beckmann model-family mismatch. Report Q tails, orientation, both widths and biases, ratio, geometric mean, product, RMS, normalized gap and scalar biases. Use the full reference raster support counts alongside the independent lattice denominators. Report per-camera and pooled own/common RGB/component errors, fixed-geometry errors and residual interaction cross terms.

Cycles original and rotated references include the finite-radius point light, MULTI_GGX, indirect contributions and denoising. Independent Beckmann comparisons use HDR-only direct transport with the frozen Cycles coordinate mapping. Learned-light fitting retains original combined scene-linear targets. Treat cross-family residuals and comparisons against the HDR portion of illumination with explicit qualification. Only admitted component decompositions support full-scene component comparisons. Native sRGB previews are presentation diagnostics; quantitative analysis uses scene-linear numeric fields. The evaluation-only global gain uses spherical weights and does not alter fitted materials or radiometry.

## Exact execution proposal

After CPU completion, review `SPHERE_STAGE2_AMBIENT_JOINT_PAIR_V1.freeze.json` and the results under `docs/results/anisotropic_geometry/stage2-linear-reference-v1/`. The freeze binds each data file, admitted reference seal, synthetic panel, actual fitting/validation counts, index hash, source file, owned checkpoint budget and integration ceiling. It preserves the accepted Gate 23 native runtime and 64 GiB/4 CPU/.25 CUDA fraction limits. Both reference/compatibility phases precede either training phase. Native histories have 9,000-second watchdogs each; the held phases have 14,400 seconds each. The whole-batch limit is 72,000 seconds plus 30-second kill grace. These are ceilings; actual computation is reported. No automatic retries or endpoint selection.

The execution requires explicit approval of the exact clean commit and freeze digest. Following approval, generate the exact authorization using the frozen plan and `sphere_stage2_joint_plan.authorization`. Use the persistent tmux server on the approved host.

```bash
export SPHERE_STAGE2_JOINT_AUTH=/home/isavand/paper/evidence/sphere-stage2-ambient-joint-pair-v1-authorization.json
/home/isavand/farima/bin/python3 -B - <<'PY'
from pathlib import Path
import os, subprocess
from experiments import sphere_stage2_joint_plan as p
freeze=p.ROOT/p.FREEZE
digest=p.g.digest(freeze)
f=p.frozen(freeze,digest)
commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
p.g.write(Path(os.environ['SPHERE_STAGE2_JOINT_AUTH']),p.authorization(f,commit,digest))
PY
bash experiments/run_sphere_stage2_joint.sh
```

The launcher creates a fresh output root, records authorization and freeze, and executes all ordered phases and verification in one persistent session. On mandatory failure, preserve native and host evidence and stop. No material optimization is authorized by the reference prerequisite.
