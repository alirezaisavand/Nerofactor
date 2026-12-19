# Sphere Stage-II held-only HDR quadrature continuation V1

Retain both independently verified 10k Final-Ambient-Joint histories from the original batch. The original first Oracle held integration failed before either recovered field was independently rendered. Its 256²/512² pair has 90 of 280 pixels above the absolute tolerance, and its first refined pixel 28218 still differs by .005570 in original-light red RGB at 1024²/2048². The 32-pixel refinement allowance and angular rule are insufficient for this HDR. [Original diagnosis](../results/anisotropic_geometry/stage2-ambient-joint-pair-v1/VALIDATION_AND_DIAGNOSIS.md).

## Numerical method

Integrate the same Kurt/Beckmann kernel, positive-facing support, visibility predicate, radiometric HDR lookup, and zero-indirect directional model. Keep every original held camera, 32-square lattice, physical correspondence rule, five receiving routes, and fixed-material Oracle control. The recovered material and illumination are reloaded from the two authenticated numeric state exports. Neither geometry nor material is optimized.

Use environment-aligned radiance stratification and balanced multiple-importance quadrature. Four equally allocated proposals sample the original HDR raster, its +90-degree Z rotation, cosine-weighted incidence, and Gaussian Beckmann slopes. For the HDR proposals, cell probability is proportional to the immediate-neighbour upper RGB envelope times exact equirectangular cell solid angle. A positive floor gives complete spherical support. Sample uniformly in solid angle within the selected texel cell. This proposal uses the measured HDR structure, including small bright regions. Evaluate the original bilinear HDR at every actual direction.

Reuse the Gaussian polar slope transformation from the established Beckmann slope-space integral. Draw `r=sqrt(-log(1-u))` and `phi=2*pi*v`, form principal slopes `(mx*r*cos(phi),my*r*sin(phi))`, normalize the half vector and reflect the outgoing direction. The incident-space density is `D(h)*(n·h)/(4*(wo·h))`, obtained from the Beckmann half-vector density and reflection Jacobian. The full Gaussian proposal is unconditional. Reflections leaving the upper hemisphere carry zero contribution. No accepted-sample renormalization or finite slope cutoff is applied. The constant-light CPU control compares directly against `benchmarks.beckmann_reflectance_v2.integrate` at order 128, including an aspect ratio above 21.

The balance density is the arithmetic mean of all four directional densities. Every upper-hemisphere contribution is the unchanged `f*Li*cos*visibility` divided by that density, averaged over the four equally allocated streams. Two independently scrambled, fixed-seed Sobol sets are nested by prefix. Use 2^13 and 2^14 samples per proposal and scramble initially. Refine absolute failures first, then the largest normalized contributions to failing pooled checks in batches of at most 32 observations. Retain all suffix sums and the actual point-specific levels. The upper limit is 2^18 samples per proposal/scramble. Apply the original .003 maximum absolute and .002 pooled relative L2 criteria per light and component to each scramble's adjacent-level pair, the two fine scrambles, and the mean coarse/fine pair. These are numerical convergence checks, not a proof of integration error bounds.

The independent reference witness uses a second, texture-aligned spherical tensor-product rule, with accurate equirectangular cell solid angles and midpoint sampling in cosine latitude. It does not use the importance PDF or Sobol tapes. Compare heights 2048 and 4096 (width twice height), progressing once to the frozen 8192 height if necessary. Require the original convergence criteria for adjacent aligned grids and agreement between the accepted fine grid and the nested-mixture result. The four validation states are the original failing Oracle pixel, the most grazing positive-facing Oracle pixel in camera 10, and the recovered N-A and T-A fields at the failed pixel or closest panel index. This tests both HDR orientations and, for the recovered fields, the actual learned illumination and narrow learned lobes. The complete held integration begins only if all four witnesses pass. Geometry and endpoint material predictions are captured once before these tests for reuse. A failed mandatory gate or work cap stops the continuation.

## Frozen evaluation and cost

Reuse the original endpoint receipt, numeric weights, independent compatibility receipts, material and lighting definitions, HDR and Oracle geometry identities. Authenticate the original failed capture and require exact pixel identity for camera 10's Oracle panel. Use the corrected FP64-predicate visibility backend with the same FP32 ray origin/direction convention and the original shadow offset/depth policy. The rectangular native BVH calls pad off-hemisphere proposal slots with upper-support directions whose weights are zero; these slots remain charged. Share each field's visibility across all its lighting routes. The fixed and learned fields have separate slope proposals. Undefined fixed-material observations retain zero placeholders and never enter a BRDF integral.

The exact work ceilings are 24 billion direction slots (each includes the attempted BRDF and visibility slot), 72 billion light-direction slots, 10,240 Oracle primary rays and 5,602 receiving material predictor points. Both scrambles, all proposals, aligned-grid validation and rectangular padding count toward the ceilings. The prospective initial integration over at most 21,444 field/point combinations costs at most 2,810,707,968 direction slots. The maximum aligned validation budget is 704,643,072 slots plus at most 8,388,608 nested-mixture slots for its four points. Actual Oracle foreground support is likely appreciably smaller than its 10,240-ray bound. Further refinement is capped globally by 24 billion slots. No retries, optimizer updates or checkpoint deserializations. Preserve the unresolved evidence on failure.

Use the original native A100 and image, four CPUs, 64 GiB RAM with no swap, .25 CUDA allocator fraction, 128 PIDs, 2 GiB shared memory, 1 GiB native captured outputs, 28,800-second native watchdog (28,740 inner), 30-second kill grace, then 1,800-second CPU verification/reporting watchdog. The original failure processed approximately 97 million direction slots in 11.45 s including setup, but the new mixture includes extra PDF work and learned-light queries. Base work is expected to be several billion slots. Allow approximately 1–5 GPU hours depending on actual refinement and throughput, with the fixed 8-hour native ceiling. This is an estimate, not a measured GPU benchmark or assurance of convergence.

File-only verification authenticates each saved suffix, replays adaptive choices and original threshold decisions, reconstructs actual work counts and the five-route arrays, verifies the independent witnesses and support, and executes the original physical and rendering scoring with the archived training receipt/light-map locations. Figures and a comparative report use only the new held captures and archived trajectories. Keep the full-scene Cycles/model-family discrepancy, raw/gain-aligned illumination, physical parameter-equivalent GGX/Beckmann comparison, residual interactions and diffuse/specular separation as previously specified.

## Exact approval and execution

- Protocol `sphere-stage2-held-hdr-continuation-v1`
- Freeze `docs/protocols/SPHERE_STAGE2_HELD_HDR_CONTINUATION_V1.freeze.json`
- Freeze SHA-256 `0b8916b2ebc4bc283c4f59a2fbd90e4afcfaea9c91f4d0407e149be0228ce8c4`
- Fresh output `/home/isavand/paper/evidence/sphere-stage2-held-hdr-continuation-v1-3d50f8e73df9474cb679c63e836f4a9b`
- Launcher `experiments/run_sphere_stage2_held_continuation.sh`

After separate approval of the final clean source commit and freeze, generate the exact authorization using the existing frozen-plan helper and launch through the persistent tmux server.

```bash
export SPHERE_STAGE2_HELD_AUTH=/home/isavand/paper/evidence/sphere-stage2-held-hdr-continuation-v1-authorization.json
/home/isavand/farima/bin/python3 -B - <<'PY'
from pathlib import Path
import os,subprocess
from experiments import sphere_stage2_held_continuation as c
path=c.ROOT/c.FREEZE
digest=c.g.digest(path)
f=c.frozen(path,digest)
commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
c.g.write(Path(os.environ['SPHERE_STAGE2_HELD_AUTH']),c.authorization(f,commit,digest))
PY
bash experiments/run_sphere_stage2_held_continuation.sh
```

No new scientific rendering was performed during preparation. The exact GPU execution remains separately controlled.
