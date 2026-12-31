# Sphere Stage-II identifiability V3 held-only completion

Reuse the four verified 10k V3 histories and 33 converged held camera–arm captures. The remaining cases are C-L cameras 40, 50, 60, 70, 80, 90 and 100. Preserve the partial three-camera report and all original receipts. [V3 execution and partial science](../results/anisotropic_geometry/stage2-identifiability-v3/execution/RESULTS.md)

## Numerical contract

Camera 40 resumes from its authenticated, incomplete suffix ledger and saved material field. Replay the original adaptive controller and require its level-18 stop at pixel 23350. The original red specular estimate under learned light changed by .003750769356 from 2.562017946 to 2.565768715. The archived sums become the integration prefix. The first new work is the level-19 suffix for that pixel. Six later cameras use the original initial levels and adaptive selection. All seven cases use the same four proposals, eight scrambled Sobol streams, seeds, balance weights, visibility, integration chunks and support. Extend the existing tapes and permit targeted refinement up to level 21.

Retain the original .003 maximum absolute and .002 relative L2 limits on both independent adjacent pairs, the two fine scrambles and the mean adjacent pair, for all components and illumination routes. Any remaining failure at level 21 or a resource cap stops the run. File-only verification replays the archived 33 and new seven convergence ledgers and checks the old and corrected camera-40 decisions. It verifies work counts, the numeric C-L state and exact state identities for the archived arms. The scientific comparison uses the original pooled and per-camera metric code over all ten cameras. It generates the comparison figures and reports material, illumination, compensation and relighting, preserving the matched-support denominators.

Only the numeric C-L endpoint is loaded. Camera 40 keeps its archived material field, and six later cameras require 1,680 material predictor observations. The three routes remain estimated illumination, true original HDR and rotated HDR. Optimization, checkpoint deserialization and regeneration of independent references are outside the batch.

## Bound and execution identity

Allow at most 6,000,000,000 **new** direction/visibility slots and 18,000,000,000 light-direction slots across the seven cases. This global ceiling bounds refinement well below a full level-21 raster. At level 21, one pixel consumes at most (8\cdot2^{21}) slots including the original lower levels. Reused sums incur zero new slots. Keep the pinned A100 GPU 0, four CPU cores, 64 GiB RAM without swap, .25 CUDA allocator fraction, 128 PIDs, 2 GiB shared memory and 512 MiB new numeric output cap. Use 7,200 s native, 1,800 s file-only and 9,200 s overall watchdogs with 30 s host kill grace. No retry is authorized. Based on the V3 measured work, the ceiling corresponds to roughly ten minutes at V3's aggregate throughput. The higher fraction of learned-light directions and refinement on small pixel sets can increase the actual runtime.

- Protocol `sphere-stage2-identifiability-v3-held-finish-v1`
- Freeze `docs/protocols/SPHERE_STAGE2_IDENTIFIABILITY_V3_HELD_FINISH_V1.freeze.json`
- Fresh output `/home/isavand/paper/evidence/sphere-stage2-identifiability-v3-held-finish-v1-a42604706cef4c3aac7eb2dd55a71f9c`
- Launcher `experiments/run_sphere_identifiability_held_finish.sh`

After exact approval of the clean commit and freeze, generate authorization and launch from persistent tmux.

```bash
export SPHERE_IDENTIFIABILITY_HELD_FINISH_AUTH=/home/isavand/paper/evidence/sphere-identifiability-held-finish-authorization.json
/home/isavand/farima/bin/python3 -B - <<'PY'
import os
from pathlib import Path
import subprocess
from experiments import sphere_identifiability_held_finish as p
freeze = p.ROOT/p.FREEZE
digest = p.g.digest(freeze)
commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
p.g.write(Path(os.environ['SPHERE_IDENTIFIABILITY_HELD_FINISH_AUTH']),
          p.authorization(p.frozen(freeze,digest),commit,digest))
PY
bash experiments/run_sphere_identifiability_held_finish.sh
```

The B-K saturation review and separate no-training follow-up recommendation are recorded alongside preparation. [B-K trajectory and mechanisms](../results/anisotropic_geometry/stage2-identifiability-v3/held-finish-preparation/B_K_SATURATION.md)
