# Donut matched material × geometry-method generalization

Select Donut for the next independent geometry experiment. It supplies a connected genus-one surface, inner-wall self-occlusion and a through-hole absent from Sphere and Smoothcylinder. The preserved [camera-0 reproduction](../DONUT_CAMERA0_REPRODUCTION_RESULTS_V1.md) and archived Donut source inspection authenticate the Blender scene, exact evaluated mesh, HDR, authored material, original calibration and separately exported axial depth. Camera zero reproduced at 90.77 dB full-image RGB. That result supports the source pipeline at that camera. It does not establish byte-equivalent RGB at all historical poses.

## Acquisition first

Render both material conditions from the same recovered scene and Blender 4.5.16 LTS build `3f6797307da5`. Apply all 100 archived camera matrices in order. Use the existing 89/1/10 split (validation ID 5, held IDs 10,20,…,100). The 250 test calibrations lack matching RGB and are excluded. Torus geometry, generated-coordinate tangent construction, .25-turn rotation, multiscatter GGX, .35 roughness, .8 metallicity, base color, HDR strength .2, 1000 W finite point emitter, Cycles GI, denoising, AgX and 1080² raster are held fixed. The only material toggle is anisotropy 0 versus 1. At fixed .35 roughness, the squared-roughness parameter remains the geometric mean of the principal GGX slope widths. This does not guarantee equal reflected energy or highlight shape. The labels describe authored Principled settings and do not treat the frozen Beckmann-derived T-A features as a matched Cycles forward model.

Both conditions are rendered rather than combining archived 16-bit images with newly generated material twins. The archived camera-0 transport is independent corroboration, and the old all-view RGB remains contextual. Earlier Donut material-recovery captures and historical G/A mesh are not equivalent full-frame mask-free Stage-I experiments under either sealed material condition. Reuse their Oracle mesh and calibration evidence only. No existing 300k history substitutes for these four cells.

Capture 200 seed-0 observations, alternating I then A at each camera, and 18 seed-1 repeats at fixed fitting-view elevation order statistics. Freeze maximum 4096 Cycles samples, adaptive .01 and the existing scene settings. Mute only the compositor file side-output for encoded depth, leaving the reviewed RGB path intact. Retain raw opaque 16-bit RGBA PNGs. Export the same round-to-nearest 16→8-bit RGB display transport for each training condition. Record every attempt, completion, pose error, and file identity. Full-frame casts of the archived Oracle mesh create evaluation support after capture. No alpha-derived or reference supervision enters training. Record the Sphere-style precision and contrast checks on eroded foreground, using the region outside an eight-pixel dilation for stable background comparison. Require repeat RMS ≤3 codes and fitting background RMS ≤2 codes per channel. Require at least 45 fitting views with at least 10% foreground contrast exceeding two codes and three times repeat uncertainty in some channel. Output no training seal on failure. Do not fill, tune or retry.

The acquisition freeze covers 218 renders, 1,041,511,219,200 maximum pixel-sample slots and 116,640,000 offline Oracle rays, CPU only on 16 cores, 64 GiB virtual space, 8 GiB output and a 48-hour watchdog plus 30 seconds. The authenticated 273 s camera-0 render on eight cores implies roughly 16.5 sequential hours at that rate, before analysis. The 16-core time may differ. No new rendering is part of present preparation.

Once the exact acquisition commit and digest are separately authorized, invoke the following from the approved clean checkout in persistent tmux. Only acquisition and file-only verification are authorized in that phase.

```bash
auth=/home/isavand/paper/evidence/donut-geometry-matched-acquisition-v1-authorization.json
/home/isavand/farima/bin/python3 -B - "$auth" <<'PY'
import subprocess
import sys
from pathlib import Path
from experiments import donut_geometry_acquisition as p
commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
p.g.write(Path(sys.argv[1]),p.authorize(commit,p.g.digest(p.FREEZE)))
PY
bash experiments/run_donut_geometry_acquisition.sh "$auth"
```

## Fixed 2×2 geometry comparison

| Authored material | Official NeRO scalar Stage I | Frozen V2 tensor Stage I |
|---|---|---|
| Isotropic | N-I, 72 features | T-I, 144 features |
| Anisotropic | N-A, 72 features | T-A, 144 features |

One seed-6033 history per cell, independent fresh initialization, paired common component fingerprints and matching full-frame observation inventory. Run N-I, T-I, N-A, T-A in that fixed order. Use the pinned official NeRO source `89166a96ea81141dfeec5ba0fc541ccaec92aae4` and the fused T-A implementation and weights from Smoothcylinder. Preserve the original 300k learning-rate horizon and endpoint, 512 rays/update, mask-free NeRO geometry losses, adaptive sampling behavior of the original trainer, warmup, optimizer, background representation, validation every 5k and checkpoint retention at 1k/50k/150k/300k. No extra loss or new appearance variant. Keep masks, geometry, truth material, depth and held RGB outside every optimizer mount. Compare actual main ray and RNG digests, report shuffle or render-dependent divergence, and preserve native arithmetic. The architecture effect includes representation differences beyond anisotropy; the method-by-material interaction estimates whether its geometry benefit is specifically larger under anisotropic observations within this acquisition.

Extract both official and shared-policy meshes from a single 512³ grid at each 50k/150k/300k endpoint. The **300k shared-policy geometry** is primary. Earlier endpoints and official extraction are secondary. Fixed totals are 1.2M updates, 614.4M training rays, 98.304B final training sample slots, 240 native validations, 16 fresh owned CPU checkpoint reads and 12 SDF grids across the four cells. Mount the already authenticated runtime, weights and RGB-only inputs. Reserve about 36–40 A100 hours using observed Smoothcylinder timing as an estimate, plus extraction and CPU scoring. Keep each existing per-phase watchdog. A training execution freeze and authorization will bind actual acquisition and staged-file identities after admission. The prepared role binding deliberately rejects unsealed or reversed observations.

## Prospective scoring and interpretation

At every endpoint and extraction policy, use the existing triangle-distance, topology and signed outward-normal methods. The primary error is symmetric mean triangle distance divided by the Oracle bounding-box diagonal. Draw 131,072 area-uniform surface samples per direction and repeat independently with seeds 6033 and 6034, using the shared estimator across cells. Retain raw distances, directional median/p95/p99, F-scores at 0.5%, 1% and 2% of the diagonal, and all components. Report both repeats and geometry-dependent numerical distance bounds against the actual triangulated mesh. Treat them as measurement evidence, with only one optimization seed per cell. Separate full-surface from fitting-visible reference accuracy. A reference point is fitting-visible if it is in front and in frame in any fitting camera and the first reference-surface hit agrees within .0005 scene units.

On the 10 held cameras, report full-raster silhouette IoU, precision, recall, misses and excess with explicit counts, and own- and common-hit axial-depth and signed-normal distributions. Qualify reconstructed orientation using the endpoint SDF sign and keep archive winding evidence unchanged. Use reference ray paths to define inner versus outer wall by the sign of the outward reference normal dotted with the radial XY direction; divide each wall into upper/lower halves by reference Z. Report median and p95 region depth/angle error and missing/excess support separately. Evaluate central-hole closure on enclosed connected background components of the Oracle silhouette, counting only the component containing the projected torus center when it is enclosed. Report unevaluable hole views. Preserve the complete topology table, including manifoldness, genus where defined, spurious components and surface closures. Report wall clock, peak GPU memory, validation trajectories, actual optimizer exposure and extraction/verification work.

Let G_I = distance(N-I) − distance(T-I) and G_A = distance(N-A) − distance(T-A). Report both gains and G_A − G_I on each replicate and visibility scope. The directional scientific expectation is positive G_A and positive interaction on both primary measurements. For a practically promising result require at least 10% relative error improvement on A on both distance measurements, <=0.5 percentage points silhouette IoU loss on either material, and no newly closed central hole on held views where the corresponding NeRO preserves it. Report I harm if T-I distance worsens by more than 10% on both measurements, and report regional trade-offs independently. A scene-level positive result broadens the evidence to an object with a through-hole. It does not establish cross-seed generalization or a universal anisotropy mechanism.
