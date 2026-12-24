# Sphere Stage-II material–illumination identifiability V2

V1 stopped before fitting. Its independent authored Beckmann HDR reference converged, while the 32-draw native RGB estimate had pooled standard error .030590 against a .021227 limit. Specular variation dominated. The original V1 execution, authorization, freeze and result remain immutable. [Verified V1 stop](../results/anisotropic_geometry/stage2-identifiability-v1/execution/RESULTS.md)

## Native authored-material compatibility

Run exactly 512 fresh independent draws on the same 24 authored points. Preserve the native shader, visibility, per-draw sample counts, Gaussian specular tapes, fixed diffuse radial strata and randomized diffuse azimuth. Use zero-based draw index (j) with specular seed (900000+j) and diffuse-azimuth seed (1900000+j). The first 32 seed pairs match V1. All 512 draws are generated inside the V2 execution. Save each draw's component values, seed pair, direction hashes and the existing incident-light witness.

Report diffuse, specular and total RGB agreement and precision for the first 32, 64, 128, 256 and 512 draws. Each estimate uses the prefix mean and the prefix sample standard deviation divided by the square root of its draw count. Preserve the .001 absolute and .02 relative compatibility thresholds, six-SE allowance, FP32 guard, deterministic grid discrepancy term and precision limit. Use only the 512-draw total RGB verdict for admission. File-only verification replays all five prefixes and writes `authored-compatibility.json`. A failed final verdict stops the batch before sensitivity or optimization. The launcher attempts file-only verification of that stop and retains its nonzero native exit. Increased sampling reduces uncertainty and can expose a mean discrepancy that was unresolved at 32 draws.

## Matched scientific protocol and bounds

The [V1 scientific protocol](SPHERE_STAGE2_IDENTIFIABILITY_V1.md) governs all other phases. Use the same authenticated Oracle geometry, 2,848 fitting observations, validation panel, ten held cameras, independent HDR integration and numerical convergence thresholds. Run B-K, B-L, C-K and C-L with the same initialization, loss, sampling, optimizer and fixed 10k budgets. Keep the same checkpoints, held evaluation, pooled factorial analysis and figures.

The authored compatibility ceiling is 512 shader calls and 18,874,368 shadow-ray slots, an increase of 480 calls and 17,694,720 slots. Independent integration ceilings, native training work, resource limits and all watchdogs are unchanged. Use GPU 0 in the same frozen image. There are no automatic retries and no additional training variants.

- Protocol `sphere-stage2-identifiability-v2`
- Freeze `docs/protocols/SPHERE_STAGE2_IDENTIFIABILITY_V2.freeze.json`
- Fresh output `/home/isavand/paper/evidence/sphere-stage2-identifiability-v2-f2c7ef0ee8984e14938a49e7a336de80`
- Launcher `experiments/run_sphere_stage2_identifiability.sh`

After separate approval of the exact clean V2 commit and freeze digest, generate a fresh V2 authorization from the approved checkout and invoke the existing launcher from an independently persistent tmux server.

```bash
export SPHERE_STAGE2_IDENTIFIABILITY_AUTH=/home/isavand/paper/evidence/sphere-stage2-identifiability-v2-authorization.json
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

## CPU preparation checks

The archived 32-draw capture replayed with the original numerical verdict and exact reported SE. CPU fixtures exercised all 512 draw indices and seed pairs, verified all five cumulative calculations, and replayed a synthetic final failure through the file-only verifier without opening a fitting admission. The freeze comparison confirmed that only native authored draw accounting, source identities and execution provenance changed. All 22 focused and related tests passed. The pinned Python 3.8.10 container also passed the CPU-only cumulative compatibility and generated trainer identity checks. No native draws or GPU work were performed during preparation.
