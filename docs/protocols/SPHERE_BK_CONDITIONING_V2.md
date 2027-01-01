# Sphere B-K conditioning V2 continuation

[V1 passed the escape-step gate and stopped at B-P startup](../results/anisotropic_geometry/stage2-identifiability-v3/bk-conditioning-v1/RESULTS.md). The rebound trainer now receives `replay=False` explicitly. The focused CPU test invokes the actual rebound trainer with authenticated staged inputs, compiles the generated source, constructs its acquisition and reaches the fixed-HDR runtime check before stopping. It also verifies that staging rejects foreign escape provenance. Six focused CPU tests passed.

V2 authenticates the V1 escape verification, receipt, source commit, freeze, authorization, completion and cleanup records. It retains the original escape verification bytes and binds their V1 identity into the new scalar compatibility receipt. The B-P worker receives the original fitting inputs and fixed HDR through the existing read-only mounts.

The batch runs file-only staging, one fresh B-P history at exactly 10,000 updates, training verification, independent held evaluation and reporting. The [V1 scientific definitions](SPHERE_BK_CONDITIONING_V1.md) apply, including the spectral hinge with knee 2 and scale .01√.001, optimizer, exact sampling ledgers, five fresh owned checkpoint reads, ten held cameras, original and rotated HDR, convergence criteria and archived B-K comparator. Report Q, widths, saturation, orientation, color, metallicity, component errors and relighting. Escape rendering and historical checkpoint loads have zero budget.

Training keeps its 9,000-second watchdog and original shadow-slot budget. Held keeps its 7,200-second watchdog, four billion direction slots and eight billion light slots. The reduced overall watchdog is 20,700 seconds with 30 seconds of kill grace. A100 GPU 0, four CPUs, memory limits and output caps are inherited. The expected execution time is approximately 15–35 GPU minutes, depending on held convergence. Mandatory failures stop the batch with evidence preserved.

- Protocol `sphere-bk-conditioning-v2`
- Freeze `docs/protocols/SPHERE_BK_CONDITIONING_V2.freeze.json`
- Fresh output `/home/isavand/paper/evidence/sphere-bk-conditioning-v2-f1a0246bab094026b71a84b18a04839a`
- Launcher `experiments/run_sphere_bk_conditioning.sh`

After approval of the exact commit and freeze, generate a fresh authorization from the clean checkout and invoke the tracked launcher from persistent tmux.

```bash
export SPHERE_BK_CONDITIONING_AUTH=/home/isavand/paper/evidence/sphere-bk-conditioning-v2-authorization.json
/home/isavand/farima/bin/python3 -B - <<'PY'
import os
from pathlib import Path
import subprocess
from experiments import sphere_bk_conditioning as p

freeze = p.ROOT / p.FREEZE
digest = p.g.digest(freeze)
commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
p.g.write(Path(os.environ['SPHERE_BK_CONDITIONING_AUTH']),
          p.authorization(p.frozen(freeze, digest), commit, digest))
PY
bash experiments/run_sphere_bk_conditioning.sh
```
