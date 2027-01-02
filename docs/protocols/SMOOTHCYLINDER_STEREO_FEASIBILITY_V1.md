# Smoothcylinder calibrated stereo feasibility

Original T-A remains the accepted baseline. Sparse consensus guidance improved cap placement, planarity and normals after switch-off, with an overall non-harm failure on sidewall and rim depth. Preserve those mixed results and the earlier negative ablations. This acquisition-only pilot asks whether calibrated fitting RGB supplies independent first-surface placement evidence. No run or geometry optimizer is authorized by this preparation. [Verified consensus-guided geometry](../results/anisotropic_geometry/smoothcylinder-consensus-screen-v1/execution/RESULTS.md)

## Acquisition inputs and estimator

Reuse the Gate 38 two-lane methodology and the authenticated Smoothcylinder calibration, with the original scene coordinates divided by two. Use a bounded CPU plane sweep in place of the proposed Gate 38 CUDA PatchMatch dependency. Local zero-mean normalized cross-correlation is insensitive to positive affine brightness changes within a patch. Strongly view-dependent highlights, weak texture, and steep surfaces can still make matching unreliable. A plane sweep uses fronto-parallel local patches, so this pilot can be conservative on the sidewall and at depth discontinuities.

Select eight panel cameras by fixed fitting ordinals 0, 11, …, 77. The panel views never serve as sources. Partition the rest of the fitting list by alternating ordinal into disjoint A and B pools. Select four sources from each pool per receiver using camera-center angular distance from 15° and camera ID to break ties. Allowed baseline proxies are 6–55° for panel solves and 4–60° for source-map solves. The upper panel limit admits four calibration-only sources per lane for camera 87. Sources of a source map use its own pool. All cameras are in the original fitting split. The frozen worklist covers 77 images and 61 solves, 30 in A and 31 in B.

Hash and decode only these fitting RGB images. Use BOX reduction from 1080² to 360², retaining the center of every odd-sized block as the exact native calibration ray. Shift the scaled principal point by −.5 on both axes for integer-index MVS rays. Sweep 192 uniformly spaced inverse axial depths spanning the normalized unit-scene envelope (approximately optical Z 1–3), using camera translations and the existing unit domain only. There is no surface, cylinder, silhouette, foreground, or proxy constraint. Search unmasked rasters.

Per plane, compute 7×7 ZNCC in each of four warped sources, rejecting incomplete or behind-camera patches and local grayscale standard deviation below .02. Retain the second-highest source score at each plane, so two sources must reach .65. Require peak prominence .03 over competitors outside ±2 planes, and reject endpoint winners. Refine interior peaks by a bounded three-plane quadratic fit in inverse depth. Save each lane's axial depth, ZNCC, peak margin and texture eligibility. Zero depth encodes abstention.

Require two positive lane estimates and ray-depth difference ≤.012 scene units. For A's point, read the four B-source maps at nearest projected centers and reciprocally for B. Each direction needs at least two distinct consistent sources, ray triangulation angle ≥5°, roundtrip error ≤1 pixel and ray-depth error ≤.012. Check the candidate's source ray depth against the source estimate as well, with nearer source hits recorded as occlusions and excluded from voting. Accepted depth is the average of the two axial estimates. Save the cross-lane spread, vote counts and rejected/accepted tallies. Shared reference RGB and calibration can still create correlated errors despite disjoint source views. The acquisition API receives RGB identities, camera matrices and the worklist only. The depth and original T-A mesh files are opened in the scoring phase after the numeric acquisition receipt has sealed every capture.

## Prospective scoring and decision

Score at native centers (row and column `3j+1`) using the existing registered axial-depth conversion and cap, sidewall and rim definitions. These regions and all reference or mesh data are offline evaluation only. Report own-support coverage and signed/absolute axial error distributions, false foreground and missing sites, and identical-pixel errors against original T-A at its 50k shared-policy mesh. Ray-cast that mesh at the same pixel centers for comparison only. Report signed recovered cap height on common support. Plot RGB, photometric change, accepted depth and matched signed errors.

Require at least 90% overall accepted foreground precision. In each of cap, sidewall and rim, a view is eligible at 100 reference sites. A passing view needs at least 100 reliable sites, at least 25% coverage, and occupancy in at least half of eligible 4×4 bounding-box cells (16 reference sites per eligible cell and 10 accepted sites per occupied cell). Also require absolute axial median ≤.012 and p90 ≤.030 in that view. At least four views per region must be eligible, and at least 75% must pass. Require four passing cap views with at least 100 identical T-A hits each and a median paired camera-level improvement of at least .005 scene units. Insufficient support is a negative feasibility result, including where the conditional error is low. These are screening margins for sparse initial evidence. They do not imply full-resolution target admission or authorize geometry optimization.

For specularity diagnostics, project offline truth points into the exact selected sources, keeping only source depth-verified visible matches. Require at least two such matches in each lane. Bin median absolute luma change across those matches at .05 and .15 on the normalized image scale. Record each bin's denominator and undefined counts, both lanes' photometric acceptance, lane spread and agreement, final coverage, and accepted axial error by region. These cohorts test associations with view-dependent appearance while reducing true occlusion confounding. They cannot isolate specular transport from image resolution, calibration residuals, and reflectance or illumination variation. Rejecting unstable estimates is an intended outcome. No gap filling, depth rescaling against reference, or threshold retuning is part of this run.

## Exact execution proposal

- Protocol `smoothcylinder-stereo-feasibility-v1`
- Freeze `docs/protocols/SMOOTHCYLINDER_STEREO_FEASIBILITY_V1.freeze.json`
- Output `/home/isavand/paper/evidence/smoothcylinder-stereo-feasibility-v1-71d15b03217046f8a3a4495d7cbaf62e`
- Four CPU cores, 16 GiB virtual address space, 512 MiB outputs, one-hour watchdog plus 30 seconds kill grace. No GPU, renderer, checkpoints or optimizer, and no retries.

The frozen ceilings cover 7,905,600 map sites, 46,848 source-plane evaluations (93,696 image/support warps), and 6,071,500,800 source-plane pixel slots. There are at most 8,294,400 reciprocal checks, 8,294,400 offline photometric transfers and 1,036,800 T-A evaluation rays. The image and runtime fixture is CPU only. No real depth map was generated in preparation.

Upon separate exact approval, generate the authorization outside the checkout and run the tracked launcher once from the clean source. Redirect the host console to a fresh path outside the output directory and retain it with the exit record.

```bash
auth=/home/isavand/paper/evidence/smoothcylinder-stereo-feasibility-v1-authorization.json
/home/isavand/farima/bin/python3 -B - "$auth" <<'PY'
import subprocess
import sys
from pathlib import Path
from experiments import run_smoothcylinder_stereo as p
commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
p.g.write(Path(sys.argv[1]),p.authorization(p.g.read(p.FREEZE),commit,p.g.digest(p.FREEZE)))
PY
bash experiments/run_smoothcylinder_stereo.sh "$auth"
```
