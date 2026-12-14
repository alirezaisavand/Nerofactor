# Gate 37 V3 · Phase-specific dependency isolation

**FIX AND PROCEED with one prediction-only launch after exact approval.** Gate 37 V2 passed raster preflight and stopped at the StableNormal import boundary with zero forwards, weight loads or updates. The consumed V2 authorization and failure artifacts remain immutable. [V2 startup failure and diagnosis](../results/publication_gate37/failed-startup-v2/RESULTS.md)

The prediction entry point retains the known Gate 36 package search path in both CPU preflight and native inference. Preflight imports the full StableNormal pipeline, YOSO, the heuristic DDIM scheduler, DINOv2, and the normal and DINO ControlNet classes using the same staged source roots and class loader as the pinned predictor. It resolves Transformers and regex before emitting the output path. The host CPU geometry verifier alone applies the Gate 36 Anaconda-path exclusion before Open3D imports its dependencies. The native geometry container and pinned inference implementation keep their existing configurations. [V3 import validation](../results/publication_gate37/import-validation-v3/validation.json)

The V2 raster and all scientific definitions carry forward. The target inventory uses height 1024 and width 768. Two fixed Cat convention calls gate 76 new Bear predictions and ten authenticated reuse cases. The normal objective retains its .005 peak, active interval [1000,20000), and matched 50k geometry design. Geometry stays behind a separate authorization that binds the eventual successful V3 target seal. [V2 raster correction](BEAR_NORMAL_GUIDANCE_GATE37_V2.md) · [Accepted scientific and evaluation definitions](BEAR_NORMAL_GUIDANCE_GATE37_V1.md)

| Item | Exact identity or bound |
| --- | --- |
| Protocol and phase | `bear-normal-guidance-gate37-v3`, `predictions` |
| Source | Clean published commit containing this freeze and descending from `d18de40cad79fed2fb56fb41b06946d10101322d` |
| Freeze | `docs/protocols/BEAR_NORMAL_GUIDANCE_GATE37_V3.freeze.json` |
| Freeze SHA-256 | `5d0a3401d49db5ec9ffbea7ca613c7b008e30993a9700a2d0f221bf28f1c6ab0` |
| Fresh target output | `/home/isavand/paper/evidence/bear-normal-gate37-targets-v3-c9d0330ce3ca4dfe903fe5c00b53621d` |
| Resource ceiling | One A100 GPU 0, .40 allocator fraction, four CPUs, 3 GiB outputs, 3,600 s watchdog and 30 s kill grace |
| Work ceiling | Two Cat forwards followed by at most 76 Bear forwards after passing the convention gate. Zero training, historical checkpoint deserialization, independent rendering and retries |

After approval, generate the exact authorization in a clean checkout and run the tracked launcher in a persistent tmux pane. An import failure stops preflight before the launcher creates the output directory or starts the GPU worker. Failure of either frozen Cat condition stops the batch before Bear prediction and retains the witness evidence.

```bash
export BEAR_GATE37_COMMIT='<approved full commit>'
export BEAR_GATE37_FREEZE_SHA256=5d0a3401d49db5ec9ffbea7ca613c7b008e30993a9700a2d0f221bf28f1c6ab0
export BEAR_GATE37_TARGET_AUTH='/home/isavand/paper/evidence/bear-normal-gate37-targets-v3-c9d0330ce3ca4dfe903fe5c00b53621d-authorization.json'
test "$(git rev-parse HEAD)" = "$BEAR_GATE37_COMMIT"
/home/isavand/farima/bin/python3 -B - <<'PY'
import os
from benchmarks.bell_nero_gate29 import write
from experiments.bear_normal_gate37 import authorization, plan

env = os.environ
sha = env["BEAR_GATE37_FREEZE_SHA256"]
write(env["BEAR_GATE37_TARGET_AUTH"], authorization(plan(sha), env["BEAR_GATE37_COMMIT"], sha, "predictions"))
PY
bash experiments/run_bear_normal_gate37_targets.sh
```
