# Sphere V2 continuation CPU scoring recovery

Prepared for one separate authorization. Both authorized native histories and all four endpoint captures at 150k and 300k completed. The original verifier failed before geometry scoring because a local variable shadowed its phase configuration. The correction renames the two local held-view records and gives the verifier a fresh output destination. Training and native evaluation remain complete. [Archived execution and partial findings](../results/anisotropic_geometry/native-continuation-v1-native-complete/RESULTS.md)

- Protocol `sphere-v2-native-continuation-cpu-scoring-v1`
- [Freeze](SPHERE_V2_NATIVE_CONTINUATION_CPU_SCORING_V1.freeze.json) SHA-256 `3b2bdb8474291469304638d3096b17bf45c60894657236896cdb330ecb4c3a49`
- Fresh output `/home/isavand/paper/evidence/sphere-v2-native-continuation-cpu-scoring-v1-415baf29bc864587aaa5c12dfd7879da`
- Original scoring dictionary, four CPU threads, 64 GiB virtual address cap, 2 GiB analysis cap, 4-hour watchdog and 30-second kill grace. Zero GPU calls, checkpoint deserializations, optimizer updates, new extractions or retries.

The recovery binds the original source, freeze, authorization, exit records, successor, training and extraction receipts. It verifies archived artifacts against the original receipts, and preserves the geometry, localized deformation, historical comparison, tensor and 300k decision definitions. It writes the verification, scientific summaries, figures and failure or completion evidence under the fresh execution identity. The original run and its failed verifier remain intact. The focused CPU regression enters the actual generated verifier, reads the phase records, reaches the reference-authentication boundary, and checks that output collection leaves the original source directory unchanged.

## Execution after approval

Set the approved commit and freeze SHA-256 in the shell and use the persistent tmux session from the approved clean source.

```bash
set -euo pipefail
export APPROVED_COMMIT APPROVED_FREEZE
recovery_output=/home/isavand/paper/evidence/sphere-v2-native-continuation-cpu-scoring-v1-415baf29bc864587aaa5c12dfd7879da
export SPHERE_CONTINUATION_CPU_AUTH="${recovery_output}-authorization.json"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
/home/isavand/farima/bin/python3 -B - <<'PY'
import os
from pathlib import Path
from experiments import recover_sphere_native_continuation_scoring as r
commit, freeze = os.environ['APPROVED_COMMIT'], os.environ['APPROVED_FREEZE']
r.native.pilot.baseline.clean(commit)
path = r.native.ROOT/r.FREEZE
assert r.g.digest(path) == freeze and not r.OUTPUT.exists()
plan = r.g.read(path)
assert plan == r.proposal()
r.g.write(Path(os.environ['SPHERE_CONTINUATION_CPU_AUTH']), r.authorization(plan,commit,freeze))
PY
ulimit -v 67108864
status=0
timeout --foreground --signal=TERM --kill-after=30s 14400s taskset -c 0-3 \
    /home/isavand/farima/bin/python3 -B experiments/recover_sphere_native_continuation_scoring.py \
    --authorization "$SPHERE_CONTINUATION_CPU_AUTH" --commit "$APPROVED_COMMIT" --freeze-sha256 "$APPROVED_FREEZE" \
    >"${recovery_output}-console.txt" 2>&1 || status=$?
printf '%s\n' "$status" >"${recovery_output}-exit-code.txt"
exit "$status"
```
