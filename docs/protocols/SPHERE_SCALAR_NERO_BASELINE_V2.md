# Sphere scalar NeRO baseline V2 · startup repair

V1 stopped before Docker startup with zero native work. The Python staging CLI copied the source tree and returned empty stdout, while the launcher expected six fields. The failed authorization and output remain archived. [V1 failure record](../results/anisotropic_geometry/baseline-v1-startup-failure/RESULTS.md)

Both host commands now emit the same settings record. The shell validates the count, output identity, image digest and absolute mount-path format before assigning phase inputs. It also rejects malformed bounded launcher arguments. The native and CPU analysis phase arguments and their authorization paths are consistent with the Python dispatcher. The train, pair, extraction and verification commands retain the V1 order and limits.

The CPU fixture called the real bounded launcher and Python staging CLI in a temporary Git checkout. It verified the restricted worker inventory and stopped at a stubbed Docker image probe. With the real shell consumer, empty, short, extra-line, invalid mount, invalid image and wrong-output records all exited explicitly before any Docker probe. Invalid bounded arguments also failed explicitly. Bash syntax passed. No native phase or checkpoint loader ran.

The V1-to-V2 freeze comparison differs only in protocol, output, and hashes for the changed host files and new regression test. The approved scientific definitions, resource and work dictionaries, official source, sealed training roots, and evaluation criteria are identical. [V1 scientific design](SPHERE_SCALAR_NERO_BASELINE_V1.md) · [V2 freeze](SPHERE_SCALAR_NERO_BASELINE_V2.freeze.json)

## Launch after separate approval

- Protocol `sphere-scalar-nero-baseline-v2`
- Freeze SHA-256 `77e0b04c538520a02a75ef597faeed7480265afb563b933d775d9d8e29164d63`
- Acquisition seal SHA-256 `ac8134e0a3fa881f6801facbb47f0db388b8f253fd5882426d07525f360d78d2`
- Fresh output `/home/isavand/paper/evidence/sphere-scalar-nero-baseline-v2-91a7f956c7cc4af593da24f21d303616`

Set `APPROVED_COMMIT` and `APPROVED_FREEZE` to the exact approved V2 digests. Use the clean authorized checkout and the existing persistent tmux server.

```bash
export APPROVED_COMMIT APPROVED_FREEZE
export SPHERE_NERO_BASELINE_AUTH=/home/isavand/paper/evidence/sphere-scalar-nero-baseline-v2-91a7f956c7cc4af593da24f21d303616-authorization.json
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
