# Smoothcylinder intrinsic-normal V2

V1 completed 1,009 updates and stopped at zero-based step 1009 when no surface anchor qualified. PyTorch 1.8.1 rejected the empty anchor tensor in the tangent builder. V2 returns the existing zero scalar and zero-work ledger before invoking that builder. The active update and scheduled-ray counters continue to advance under the frozen accounting. [V1 failure and matched-prefix evidence](../results/anisotropic_geometry/smoothcylinder-intrinsic-screen-v1/RESULTS.md)

The [original scientific protocol](SMOOTHCYLINDER_INTRINSIC_SCREEN_V1.md) applies unchanged, including the tangent displacements, penalty, thresholds, weight, active window, initialization, original T-A control, optimizer, ray order, 50k endpoint, 300k learning-rate horizon, extraction schedule and held criteria. V2 starts one fresh matched history from initialization. The V1 partial run, freeze and authorization remain preserved. There are no added histories, retries, historical checkpoint reads, reference integrations or inference calls. The estimated runtime remains about two hours on one A100.

## Validation

All 17 focused and inherited CPU tests passed. In the staged worker with pinned Python 3.8.10 and PyTorch 1.8.1+cu111 and CUDA unavailable, the V1 code reproduced the empty-anchor error. V2 passed the four empty-eligibility cases, including the V1-shaped case with rendering support and no near-surface anchors. The test checks that the returned scalar matches the render tensor's dtype and device, the ledger is zero, and neither tangent construction nor an extra SDF call occurs. The planar and finite-difference fixtures also passed in that worker. Read-only preflight authenticated the historical control and native inputs. Comparing the two freezes confirmed unchanged scientific, work, resource and evaluation dictionaries.

## Proposed execution

- Protocol `smoothcylinder-intrinsic-screen-v2`
- Freeze `docs/protocols/SMOOTHCYLINDER_INTRINSIC_SCREEN_V2.freeze.json`
- Fresh output `/home/isavand/paper/evidence/smoothcylinder-intrinsic-screen-v2-f3616a738b34497898cb86c4bb5a432c`
- Launcher `experiments/run_smoothcylinder_intrinsic.sh`

After separate approval of the exact commit and freeze, generate authorization in the clean checkout and invoke the tracked launcher with the persistent tmux server available.

```bash
export SMOOTHCYLINDER_INTRINSIC_AUTH=/home/isavand/paper/evidence/smoothcylinder-intrinsic-screen-v2-authorization.json
/home/isavand/farima/bin/python3 -B - <<'PY'
import os
import subprocess
from pathlib import Path
from experiments import run_smoothcylinder_intrinsic as p

freeze = p.ROOT / p.FREEZE
digest = p.g.digest(freeze)
commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
p.g.write(Path(os.environ['SMOOTHCYLINDER_INTRINSIC_AUTH']),
          p.authorization(p.load_plan(digest), commit, digest))
PY
bash experiments/run_smoothcylinder_intrinsic.sh
```
