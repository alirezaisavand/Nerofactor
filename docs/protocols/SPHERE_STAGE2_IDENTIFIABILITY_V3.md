# Sphere Stage-II material–illumination identifiability V3

V2 passed its independent references, 512-draw native compatibility and local sensitivity checks. B-K completed 115 optimizer updates and stopped during backward at zero-based iteration 115 with a nonfinite `rotation_predictor.6.bias` gradient. The pretraining reference work and both target families have been verified. The earlier V1 precision stop and V2 partial training remain archived under their original identities. [V2 result](../results/anisotropic_geometry/stage2-identifiability-v2/RESULTS.md) · [V1 result](../results/anisotropic_geometry/stage2-identifiability-v1/execution/RESULTS.md)

## Fixed-light HDR derivative

For a nonzero direction ((x,y,z)), use polar angle (operatorname{atan2}(sqrt{x^2+y^2},z)). The V2 (arccos(z/|d|)) expression can reach its singular endpoint after FP32 rounding. Compute coordinates and interpolation in FP64 from the original native direction values, then return RGB in the original native dtype. Keep the original scene-linear texture, exposure, orientation, longitude periodicity, latitude clamping, centered texels and bilinear weights. Exactly axial directions use canonical longitude (u=.5) and the corresponding pole latitude, with a zero coordinate adjoint under the exact-pole branch. The substitution happens before evaluating the singular longitude expression. Non-pole directions retain the differentiated periodic lookup and propagate gradients through reflected directions to the tensor predictor.

Only B-K and C-K use this path. Their geometry, visibility, proposals, initialization, numeric targets, objectives, parameter groups and schedules remain the same as V2. The learned-light branches and the independent reference and held integrators retain the V2 implementations.

## Ordered execution

1. Run file-only V2 reference reuse. Authenticate its source commit, authorization, freeze, reference receipt, successful file-only verification and 512-draw admission. Copy both admitted dataset inventories byte-for-byte and bind the new admission envelopes to the V3 execution and original V2 identities. Reuse the existing scalar compatibility evidence and original reference receipt. This phase performs zero new independent integration and zero authored shader calls.
2. In a separate native diagnostic container, reconstruct original B-K from its historical initialization with the V2 lookup and frozen sampler. Allow at most 115 optimizer updates and 116 batch attempts. The last attempt is diagnostic. Do not load a checkpoint. At iteration 115, capture lookup-direction adjoints, upstream RGB adjoints, direction coordinates and RGB for up to 64 affected samples, and aggregate counts for the full lookup batch. These hooks leave the backward values intact. Require the original error, 115 successful updates, identical sampler and index bytes, and agreement of the logged loss and preclip gradient trajectories with V2 (absolute 2e-7, relative 2e-5). Require the lookup witness to localize a nonfinite direction adjoint at a rounded pole with a finite incoming RGB adjoint. If the original failure does not reproduce or the locus cannot be confirmed under those checks, stop and preserve the partial evidence.
3. After file-only replay admission, start the four fresh scientific histories in the original B-K, B-L, C-K, C-L order. In B-K, capture the corrected lookup witness at iteration 115 and require finite direction and RGB adjoints and a successful optimizer update before continuing. File-only verification also authenticates the corrected sampler and index prefix against V2. Keep all original 10k endpoints, initialization, optimizer, priors, visibility and renderer settings.
4. Complete the original independent held render, factorial analysis and figures after all four verified endpoints. Preserve the original support and interpretation rules for recovery, illumination ambiguity and the compound Cycles transport mismatch. [Scientific protocol](SPHERE_STAGE2_IDENTIFIABILITY_V1.md)

## Frozen work and execution identity

The replay ceiling is 126 native shader calls and 91,693,056 shadow slots, including initial parity and validation. Its 600 s host watchdog has a 540 s inner limit and the original 30 s kill grace. It has a 256 MiB output cap. Reference reuse and replay verification are capped at 1,200 and 600 s, respectively. The four full histories, their 20 owned checkpoint roundtrips, and the held integration work ceilings are unchanged. No diagnostic checkpoints, historical checkpoint reads, new reference integrations, extra training arms or automatic retries are included. The host batch limit is 75,000 s. The original A100 GPU 0, runtime image and CPU, memory, swap and storage restrictions remain in force.

- Protocol `sphere-stage2-identifiability-v3`
- Freeze `docs/protocols/SPHERE_STAGE2_IDENTIFIABILITY_V3.freeze.json`
- Fresh output `/home/isavand/paper/evidence/sphere-stage2-identifiability-v3-186b61697d23472292777d88a971535c`
- Launcher `experiments/run_sphere_stage2_identifiability.sh`

After separate approval of the exact clean V3 commit and freeze digest, generate a fresh authorization and launch from an independently persistent tmux server.

```bash
export SPHERE_STAGE2_IDENTIFIABILITY_AUTH=/home/isavand/paper/evidence/sphere-stage2-identifiability-v3-authorization.json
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
