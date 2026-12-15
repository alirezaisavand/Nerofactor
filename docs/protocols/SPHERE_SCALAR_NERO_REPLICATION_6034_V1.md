# Sphere scalar NeRO replication · seed 6034

Prepare one independently initialized matched pair on the authenticated Sphere acquisition. The V2 discovery screen remains inconclusive. Its anisotropic 300k symmetric error exceeded isotropic by 60.8%, but the absolute gap of .00017830 fell below the frozen .00143135 margin. The inward deformation on about 1.25% of the anisotropic surface motivates a separately predeclared local endpoint. [V2 scoring](../results/anisotropic_geometry/baseline-v2-scoring-complete/RESULTS.md)

## Frozen training and access

Run N-I on the isotropic capture and N-A on the anisotropic capture, with seed 6034 in both arms. The two sealed folders have reversed historical labels. N-I mounts the existing `training/A` inventory and N-A mounts `training/I`. Before staging, the preflight checks every one of the 180 fitting/validation RGB rasters against the original captures whose Blender anisotropy values are bound by the acquisition authorization. The workers receive only their correctly bound RGB and numeric calibration. Reference geometry, masks, depth and held RGB stay outside training.

Use official NeRO `89166a96ea81141dfeec5ba0fc541ccaec92aae4`, its 72-feature scalar IDE, original losses, initialization, Adam, background model and warmup/cosine schedule. Each uninterrupted arm has 300,000 updates at 512 rays per update with validation every 5k. Preserve the 89/1/10 fitting, validation and held split. A native width assertion and original lifecycle checks run before the history is admitted. The seed flows through the native trainer and the split-local Python RNG call. Require equal initial network fingerprints across arms and a fingerprint distinct from the V2 discovery pair. Reconstruct the actual ray order and compare per-update ray, CPU RNG and CUDA RNG digests. Report any divergence using the captured streams.

Save scalar count and mean per validation metric and the native PSNR for each call. The native estimator, validation cadence and saved previews use the original computation. The paired verifier caps each scalar log at 1 MiB and authenticates the logs through the native receipts. Retain 1k/50k/150k/300k checkpoints and both extraction policies from one 512³ SDF grid at each of 50k/150k/300k per arm. The two 300k shared-policy meshes define the decision endpoints.

## Global criterion

For each mesh, use the mean of the two area-weighted directional surface distances divided by the authenticated reference bounding-box diagonal. Use the established 262,144 samples per direction and the two frozen scoring seeds. Let \(\Delta = E_A - E_I\). Require \(\Delta > \max(0.20 E_I, 3\epsilon_E)\) and at least one adverse corroboration from held depth P95, reference-to-prediction mean distance or held silhouette IoU. Report whole-surface and fitting-visible results, directional distances, F-scores, depth and signed-normal distributions, radial bias, support, every component and topology. Treat 50k and 150k as trajectory diagnostics.

Distance targets are the authenticated triangulated surfaces. For a triangle, its largest vertex radius minus its longest edge bounds the radius of every point from below, and its largest vertex radius bounds it from above. Taking the extrema across a mesh yields a padded shell \([r_-,r_+]\). If closed, coherent edge incidence and nonzero integer winding certify that the target encloses the center, every radial ray meets that surface. An upper bound for a directional distance is then the larger of \(r_{+,source}-r_{-,target}\) and \(r_{+,target}-r_{-,source}\), plus the frozen padding. An explicit target triangle vertex gives a triangle-inequality fallback for open or uncertified targets. Record the method and bound for every mesh direction. On the saved V2 shared meshes the shell check gives .03243 and .03835 scene units, respectively, for the two directions in the isotropic and anisotropic comparisons. The former cube-wide bound was approximately 3.46 scene units. This check did not rescore V2.

For the four primary directional means use the frozen empirical Bernstein form with the mesh-specific ranges and total sampling error probability .005. Divide their summed allowances by twice the reference diagonal. Take the larger of that value and the summed absolute two-seed repeat differences. Add \(2\times 2\cdot10^{-6}\) scene units divided by the diagonal for the two arm scores. Independently check each directional estimator at 16 fixed area-sample indices against brute-force FP64 closest-triangle distances, with a per-probe absolute tolerance of .000002 scene units. This is an operational floating-point agreement check with a separate allowance, and only the sampling term has the stated probability bound. The reference-to-ideal-sphere faceting deviation remains an approximation descriptor for the geometry asset. The global score targets the actual triangulation and uses no faceting allowance in its numerical margin.

## Local criterion

On the same 300k shared-policy meshes, measure the reconstructed surface area fraction at least .01 scene units inside the authenticated median reference radius. Use primary area-uniform samples and record a repeatable spatial inventory of affected area, inward depth, lower-hemisphere concentration and visibility of the nearest reference triangle from fitting cameras. The practical margin is .005 of total reconstructed area, an excess of 0.5 percentage points. On the approximately .428-unit Sphere this corresponds to about .0115 scene units², or the area of an approximately 8° spherical cap. This requires a spatially meaningful patch in addition to a pointwise inward displacement threshold.

Require the one-sided exact lower bound on anisotropic area fraction minus the one-sided exact upper bound on isotropic area fraction to exceed .005. Use tail probability .0025 for each bound. Also require a majority of affected anisotropic samples to be below the equator and to map to fitting-visible reference triangles. Report full-surface and subgroup denominators. The local and global sampling error allocations total .01 by the union bound. The local endpoint derives from the V2 exploration and is confirmatory only in this independent seed pair.

An adverse global result with corroboration, or a passing local result without a global improvement of the same practical and numerical magnitude, supports preparing physical harmonic-moment fitting. Neither criterion passing leaves the mechanism unconfirmed for this replication. Review conflicting outcomes before proceeding. Empty endpoints remain failed geometry comparisons. The prospective scalar and anisotropic physical designs both retain 144 features. Training or fitting a teacher requires separate authorization.

## Outward normals

Use the authenticated outward reference winding. For each extracted component, compare trilinear values from its saved negative-inside SDF at .004 scene units on either side of its face centroids. The samples must have valid interpolation stencils inside the supported domain. Require at least 90% of component area to agree on polarity with a .000001 SDF difference deadband. Use that polarity for signed normal scoring. Retain all geometry and support, record unqualified faces and treat their normal scores as undefined. The saved SDFs of both V2 shared 300k meshes yielded unanimous reversed winding in the CPU check. Official sphere closure remains visible and exterior SDF stencils are ineligible. Original extraction files and V2 angle scores stay intact.

## Readiness and execution envelope

Focused CPU checks exercise the compact native observer, seed and role bindings, shell and open-surface fallback, SDF orientation, the FP64 witness, global and local decisions and the actual host CLI staging boundary. The saved-geometry check above uses only existing vertex/face and SDF arrays. The freeze comparison preserves the V2 native work and resources, source and runtime, input bytes, splits, initialization policy, optimizer and camera witness. The changes are the independent seed, correctly named material mounts, scalar recording and prospective scoring.

Budget about 16–22 hours on one A100 80 GB GPU based on the completed V2 batch, which took about 17 hours. The original watchdogs remain in place, including 36 hours per training arm and 300,600 seconds overall. Native phases retain four CPUs, 128 GiB RAM without swap and the .75 CUDA allocator fraction. Require 96 GiB free before starting. The pair has eight owned CPU checkpoint reads. CPU scoring retains the original four threads, 4-hour watchdog, 2 GiB output cap, 1,516,320,000 primary ray slots and 13,107,200 BVH distance queries. The four small independent FP64 distance checks have a separate ceiling of 256,000,000 triangle tests and use no new rays.

## Launch after separate approval

- Protocol `sphere-scalar-nero-replication-6034-v1`
- Freeze SHA-256 `99dca4ea26000f1ac23487e9857b8b514487b389eb73c19df67b66142fd31f8c`
- Acquisition seal SHA-256 `ac8134e0a3fa881f6801facbb47f0db388b8f253fd5882426d07525f360d78d2`
- Fresh output `/home/isavand/paper/evidence/sphere-scalar-nero-replication-6034-v1-c7cc2fd5c21a4b349dfdb9cf1659feb1`
- [Exact freeze](SPHERE_SCALAR_NERO_REPLICATION_6034_V1.freeze.json)

From the clean authorized checkout, set `APPROVED_COMMIT` and `APPROVED_FREEZE` to the approved source and freeze digests and use the existing persistent tmux server.

```bash
export APPROVED_COMMIT APPROVED_FREEZE
export SPHERE_NERO_BASELINE_AUTH=/home/isavand/paper/evidence/sphere-scalar-nero-replication-6034-v1-c7cc2fd5c21a4b349dfdb9cf1659feb1-authorization.json
/home/isavand/farima/bin/python3 -B - <<'PY'
import os
from pathlib import Path

from benchmarks import sphere_nero_baseline as b
from benchmarks.bell_nero_gate29 import write

commit = os.environ['APPROVED_COMMIT']
freeze = os.environ['APPROVED_FREEZE']
b.clean(commit)
plan = b.plan(freeze)
b.preflight(plan)
write(Path(os.environ['SPHERE_NERO_BASELINE_AUTH']), b.authorization(plan, commit, freeze))
PY
bash experiments/run_sphere_nero_baseline.sh
```

The batch runs the two training phases, paired verification, both extraction phases and CPU scoring in the frozen order. Stop on mandatory failure and preserve partial evidence. The batch has zero retries, historical checkpoint reads, new acquisitions, material optimization and teacher fitting.
