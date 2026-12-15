# Sphere V2 CPU scoring recovery

**Prepared for separate execution approval.** The original V2 batch accepted both native histories and all six checkpoint captures and stopped before geometry scoring. This continuation takes one pass over the archived artifacts and writes the analysis to a fresh directory. [V2 evidence](../results/anisotropic_geometry/baseline-v2-native-complete/RESULTS.md)

- Protocol `sphere-nero-v2-cpu-scoring-recovery-v1`
- Freeze SHA-256 `dbce9a0d69de4a8fd27f24a815401a1510d584b10d2ede34404df63d0f9ff611`
- Fresh output `/home/isavand/paper/evidence/sphere-scalar-nero-v2-cpu-scoring-recovery-8871ef69c22e4612807823597326cefc`
- Sealed material mapping `N-A = isotropic`, `N-I = anisotropic`. [Per-image pixel correspondence and hashes](../results/anisotropic_geometry/baseline-v2-scoring-recovery/material-correspondence.json)
- Original work limits of 1,516,320,000 primary ray slots and 13,107,200 nearest-surface queries. Four CPU threads, 64 GiB virtual address cap, up to 2 GiB analysis files, 4-hour watchdog and 30-second kill grace. No optimizer, GPU, checkpoint, field generation or photometric rendering work. [Freeze](SPHERE_NERO_V2_SCORING_RECOVERY.freeze.json)

The continuation validates the original authorization and phase receipts. The training receipt checks authenticate each large validation log by hash. The scalar reader keeps a 1 MiB chunk and the first and last 256 bytes of the current row. It preserves PSNR and SSIM at all 60 original validation steps. The analysis replays ray IDs, compares stored RNG fingerprints and checks the small stream comparison at the end of the original paired JSON. The archived per-ray data stays in place.

The shared geometry routine uses the original reference, camera populations, 262,144 area samples per direction, seeds 6033 and 6034, numerical uncertainty, corroboration and 300k shared-policy criterion. Use actual isotropic as the reference arm for the 20% margin. Evaluate all saved 50k, 150k and 300k endpoints with both extraction policies. The primary comparison measures global geometry and retains the original fitting-visible restriction.

The added descriptive dent diagnostic uses the first existing area draw and the nearest reference triangle already computed by the scorer. Flag samples at least 0.01 normalized scene units inward of the reference median radius about the authenticated origin. Record severity quantiles, affected reconstructed area and fraction, XYZ extent, lower-hemisphere count and a 10° angular histogram. Split affected samples by whether their nearest reference triangle was visible in any fitting raster. This reports nearest-reference visibility and does not trace visibility against the reconstructed surface. The radial severity statistic and threshold have no role in the primary decision.

## Execution after approval

Set the two approved SHA values and run from the clean checkout in persistent tmux, one time. The authorizer and entry check the commit, freeze, original evidence, resources and destination freshness.

```bash
set -euo pipefail
export APPROVED_COMMIT APPROVED_FREEZE
export SPHERE_SCORE_AUTH=/home/isavand/paper/evidence/sphere-scalar-nero-v2-cpu-scoring-recovery-8871ef69c22e4612807823597326cefc-authorization.json
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
/home/isavand/farima/bin/python3 -B - <<'PY'
import os
from pathlib import Path
from benchmarks.bell_nero_gate29 import digest, read, write
from experiments import recover_sphere_nero_scoring as recovery
commit = os.environ['APPROVED_COMMIT']
freeze = os.environ['APPROVED_FREEZE']
recovery.baseline.clean(commit)
path = recovery.ROOT / recovery.FREEZE
assert digest(path) == freeze
plan = read(path)
assert plan == recovery.proposal() and not recovery.OUTPUT.exists()
write(Path(os.environ['SPHERE_SCORE_AUTH']), recovery.authorization(plan, commit, freeze))
PY
ulimit -v 67108864
timeout --foreground --signal=TERM --kill-after=30s 14400s taskset -c 0-3 \
  /home/isavand/farima/bin/python3 -B experiments/recover_sphere_nero_scoring.py \
  --authorization "$SPHERE_SCORE_AUTH" --commit "$APPROVED_COMMIT" --freeze-sha256 "$APPROVED_FREEZE"
```
