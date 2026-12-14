# Gate 37 V2 · Bear raster correspondence correction

**FIX AND PROCEED with the convention and target batch after exact approval.** V2 corrects the Bear raster binding. The accepted experiment retains the two-call Cat convention witness, conditional 76-image Bear inference, ten reused Gate 36 predictions, and the matched 50k geometry pair. The normal objective, peak coefficient .005, active iterations [1000,20000), 300k learning-rate horizon and evaluation definitions carry forward exactly. [Accepted scientific design and work envelope](BEAR_NORMAL_GUIDANCE_GATE37_V1.md) · [Original preparation freeze](BEAR_NORMAL_GUIDANCE_GATE37_V1.freeze.json)

## Raster binding and CPU validation

The authoritative acquisition defines height **1024** and width **768**. Bear prediction vectors have shape `[1024,768,3]` and their validity masks have shape `[1024,768]`. RGB and mask headers report width 768 and height 1024. The implementation derives these dimensions from the acquisition source. The target preflight checks the authenticated RGB and mask files for all 86 fitting cameras, matches the reused cameras' RGB and mask identities to the Gate 36 freeze, and validates the ten sealed vector and validity arrays before GPU startup. [Authoritative Bear dimensions](../../audits/bear_gate31.py) · [Gate 36 V2 scientific evidence](../results/publication_gate36/complete-v2/RESULTS.md)

The target manifest explicitly binds `raster.height` and `raster.width`. Both geometry admission and the native loader verify those fields, the packed file identity, and the packed array's shape and memory order. The native loader also verifies the training-image raster. Packing retains the original row order and raw model-coordinate values. Native camera directions recover the original half-pixel centers, and each guide is indexed by `row * 768 + col` before the existing world-normal conversion.

Ten focused CPU tests passed. File-only preflight validated the 86 RGB/mask pairs and all ten reusable predictions on the host and in the staged Gate 36 interpreter. Real packing and lookup were exercised on cameras 4 and 12 using their authenticated intrinsics and rotations. Across nine pixels per camera, including corners, two row transitions and interior pixels, the lookup recovered the expected indices and matched direct indexing exactly for vectors and validity flags. Maximum absolute world-normal difference was 0 in the recorded fixture. Same-area transposed RGB and normal arrays, swapped packed raster metadata and missing raster metadata were rejected. [Validation evidence with prediction identities and pixel witnesses](../results/publication_gate37/raster-v2-validation/validation.json)

## Corrected execution proposal

| Item | Exact identity or bound |
| --- | --- |
| Protocol | `bear-normal-guidance-gate37-v2` |
| Source | Clean commit containing this freeze, directly descended from `b4b24d884be441ce63c89b576721dbab4a811cd2` |
| Freeze | `docs/protocols/BEAR_NORMAL_GUIDANCE_GATE37_V2.freeze.json` |
| Freeze SHA-256 | `ed7147a9caff6ab44dba6c22facd45561ac68ef531fb0ff5870f342723b69b30` |
| Fresh target output | `/home/isavand/paper/evidence/bear-normal-gate37-targets-v2-3e7458e1ec42493a895652ebe1d7fd25` |
| Fresh geometry output | `/home/isavand/paper/evidence/bear-normal-gate37-50k-v2-d0cdf581d5234a95ba722d7551186dd3` |
| Target batch | One A100 GPU 0 launch with the staged Gate 36 full model, two Cat calls then at most 76 Bear calls after a pass, four CPUs, 3 GiB outputs and a 3,600 s watchdog with 30 s kill grace |
| Geometry batch | Separate authorization binding the passed V2 target seal, two fresh 50k arms, four fresh owned checkpoint reads, two fixed 512³ extractions and inherited offline evaluation. Same resource and work ceilings as V1 |
| Mandatory stop | Preserve the evidence and stop on convention, numerical, resource or identity failure. Each batch has zero retries |

For the first authorization, set `BEAR_GATE37_MODE=predictions` and use a fresh authorization path. The tracked target launcher runs preflight before it allocates the fresh output or starts GPU inference. For the later geometry authorization, set `BEAR_GATE37_MODE=geometry` and supply the approved SHA-256 of the successful V2 `target-seal.json` through `BEAR_GATE37_TARGET_SEAL`. Run the corresponding launcher from a persistent tmux pane after the source, freeze and phase are approved.

```bash
export BEAR_GATE37_COMMIT='<approved full commit>'
export BEAR_GATE37_FREEZE_SHA256=ed7147a9caff6ab44dba6c22facd45561ac68ef531fb0ff5870f342723b69b30
test "$(git rev-parse HEAD)" = "$BEAR_GATE37_COMMIT"
/home/isavand/farima/bin/python3 -B - <<'PY'
import os
from benchmarks.bell_nero_gate29 import write
from experiments.bear_normal_gate37 import authorization, plan

env = os.environ
sha = env["BEAR_GATE37_FREEZE_SHA256"]
write(env["BEAR_GATE37_AUTH"], authorization(plan(sha), env["BEAR_GATE37_COMMIT"], sha,
      env["BEAR_GATE37_MODE"], env.get("BEAR_GATE37_TARGET_SEAL")))
PY
if [[ "$BEAR_GATE37_MODE" == predictions ]]; then
    BEAR_GATE37_TARGET_AUTH="$BEAR_GATE37_AUTH" bash experiments/run_bear_normal_gate37_targets.sh
else
    BEAR_GATE37_GEOMETRY_AUTH="$BEAR_GATE37_AUTH" bash experiments/run_bear_normal_gate37.sh
fi
```

The full-model convention remains pending the Cat witness. This revision performed only CPU checks of existing payloads and synthetic negative controls.
