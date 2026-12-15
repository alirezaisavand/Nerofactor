# Sphere scalar NeRO baseline V1

**Prepared for review.** One matched batch under `sphere-scalar-nero-baseline-v1`. The approved execution commit must be the reviewed publication of this freeze. Authorization binds the acquisition seal, upstream tree, ordered phases, resource and work dictionaries and exact fresh output. The clean launcher can generate the authorization with the helper below after approval.

- [Frozen protocol](SPHERE_SCALAR_NERO_BASELINE_V1.freeze.json)
- [Sealed baseline inputs](../results/anisotropic_geometry/acquisition-v1/baseline-inputs.json)
- [Scientific proposal](../results/anisotropic_geometry/acquisition-v1/BASELINE.md)

## Design and evaluation

Run N-I and N-A as uninterrupted official 300k histories. Use seed 6033, the same initialization and scalar shader, a learned outer NeRF, original NeuS and NeRO losses and schedules, 512 randomized fitting rays per update, and validation every 5k. Each restricted worker sees its own 89 fitting images and one validation image, with only RGB and numeric calibration. Camera calibration uses the accepted half-pixel convention. The five-thousand-step pass uses 72,900 validation rays, ending with a 196-ray chunk. The official source is pinned to `89166a96ea81141dfeec5ba0fc541ccaec92aae4`. The Gate 29 cache, FG identity gate, compatibility aliases, spawned workers, optimizer and natural 1k roundtrip checks remain in use.

Observe the exact composed native CPU permutations and the actual ray identities at the renderer's slice boundary. Record three SHA-256 values per update for the selected ray IDs and entry CPU and CUDA generator states. Given identical native code, the entry states bind its random stream. Data-dependent occlusion selection can consume different amounts of randomness, and SDF-dependent upsampling can produce different points with the same RNG states. Report actual ray and RNG mismatches and their first and last updates. Preserve the initial stability activations and native loss values over all 1,000 scheduled updates, plus all native validation metrics. Require identical initialization before extraction proceeds.

For each arm read only its fresh 1k lifecycle checkpoint and its fresh 50k, 150k and 300k endpoints. Each extraction observes a single 512³ SDF field. Produce the native sentinel extraction and the fully-inside-cell shared extraction from that field. Preserve every shared-policy component and report exact degeneracies in official exports. Compare both policies at all endpoints. A missing surface is a geometry outcome. Retain the 300k shared-policy comparison as primary.

The CPU verifier authenticates the receipts, replays the field sentinel and shared-domain cleanup, and scores all 100 calibrated rasters. Report directional distances, symmetric distance, F-scores at .005, .01 and .02 of the reference diagonal, support counts, axial and ray-range depth errors and winding-sensitive angles on paired hits. Report radius bias relative to the median recovered reference radius about the authenticated origin. Preserve per-component face membership, area and radial extents. Fitting-visible reference triangles are those hit by at least one full-resolution fitting raster. Compute the visible subset using reference geometry alone. For the predicted-to-reference restricted metric, classify each predicted sample by its nearest reference triangle. Report both restricted denominators and retain whole-surface metrics, including coverage of the less observed lower hemisphere.

Use 262,144 area-weighted samples per direction with fixed seeds 6033 and 6034. The primary estimate uses 6033. Before the outcome comparison, set epsilon to the reference triangle faceting bound about the nominal radius plus the larger of the independent repeat spread and the four-direction simultaneous empirical Bernstein sampling bound. The bound is normalized by the reference diagonal and uses a declared family error rate of .01. This uncertainty covers sampling and reference faceting under the stated model. The accepted criterion is A−I greater than both 20% of I and 3 epsilon, with worse depth tails, reference-to-predicted accuracy or held silhouette as corroboration. Camera and background witnesses remain prerequisites to a material-specific interpretation. A positive result is single-seed evidence.

## Work and resource limits

| Work | Per arm |
|---|---:|
| Optimizer updates | 300,000 |
| Fitting ray exposures | 153,600,000 |
| Native validation calls and rays | 60 and 4,374,000 |
| Final training and validation sample slots | 24,576,000,000 and 699,840,000 |
| Fresh owned CPU reads | 4 |
| Dense field points | 402,653,184 |
| Official and shared meshes | 3 each |

Use A100 80 GB GPU 0, four CPUs, 128 GiB RAM, no swap, 75% CUDA allocator cap and 16 GiB outputs per native phase. The file-only scorer uses CPUs 0–3 and at most 64 GiB virtual address space, 2 GiB analysis outputs, 1,516,320,000 ray slots and 13,107,200 nearest-surface points. Train watchdogs are 36 hours per history. Extraction watchdogs are three hours per arm. Paired precheck and final CPU verification have one and four hours respectively. The batch watchdog is 300,600 seconds, with 30-second kill grace. Gate 29 logged 7.29 hours for one 300k history. Budget roughly 16–22 hours for the pair including larger validation rasters, additional extraction and CPU geometry evaluation. Native Sphere throughput has yet to be measured.

The execution root is `/home/isavand/paper/evidence/sphere-scalar-nero-baseline-v1-17abc2d995714873acb78a94ece812dd`, with `N-I/train`, `N-A/train`, `N-I/evaluate`, `N-A/evaluate` and `analysis` under it. The launcher stops on a mandatory execution or identity failure and preserves any emitted files and exit receipts. The frozen work excludes historical checkpoint loads, retries, material updates, teacher fitting and additional photometric rendering beyond native validation.

## Launch after approval

Use a clean checkout at the approved full SHA. Run the tracked launcher from an independently persistent tmux server. Set `APPROVED_COMMIT` and `APPROVED_FREEZE` to the explicitly approved full digests.

```bash
export APPROVED_COMMIT APPROVED_FREEZE
export SPHERE_NERO_BASELINE_AUTH=/home/isavand/paper/evidence/sphere-scalar-nero-baseline-v1-17abc2d995714873acb78a94ece812dd-authorization.json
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
