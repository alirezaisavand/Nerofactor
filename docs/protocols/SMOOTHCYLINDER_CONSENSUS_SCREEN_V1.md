# Smoothcylinder sparse consensus orientation screen

Original T-A remains the geometry baseline. The original multiview consensus admission failure and the negative intrinsic V2 result stand. This exploratory screen asks whether a sparse, confidence-weighted subset can provide useful orientation information. It accepts deliberate abstention, with a separate minimum training-ray exposure budget.

## Prospective CPU policy

Use the archived valid consensus normals and confidence only. On the native pixel grid, interpolate strictly within cells for which all four corners are valid, have consensus confidence at least .25, and agree pairwise within 12°. Keep the bilinear vector direction after renormalization. Use the minimum corner confidence, multiplied by a facing factor that is zero at dot .20 and rises linearly to one at .40. This retains the original grazing rejection and reduces weight near its boundary. Abstain at unsupported edges and outside the lattice. No fills across invalid cells, no interpolation across views, no new ray casts, and no use of proxy normals. Training targets contain no reference depth, scan normals, object regions, or camera-elevation information. Calibration enters direction recovery only.

Seal the full native-pixel array before offline scoring. Use the existing fitting depth normal conversion and signed-angle metrics. Report full-raster target fraction and mean weight, reference coverage with per-view counts, cap annuli and cap elevation bins, confidence versus error, and matched raw-versus-consensus accuracy. Use the existing annuli and elevation bin boundaries. Treat normal agreement as reliability evidence, with no probability calibration. Compare raw predictions on identical target support, with the original raw validity and facing checks. In each region require at least 1,024 matched pixels per contributing camera and 12 contributing cameras for the paired gain gate. The regional absolute p90 gate uses the median of per-camera p90s on target own support with at least 1,024 scored sites per camera and 12 such cameras. The paired gate uses the median of per-camera p90 differences. A cap elevation bin is eligible with at least six cameras having 1,024 valid cap reference pixels. Evaluate all eligible bins. All numeric criteria are fixed in the accompanying CPU policy.

Ten percent coverage gives at least 51 target-bearing rays per nominal batch of 512 under uniform sampling, before the native renderer's mass and coherence checks. The mean-weight floor prevents that coverage from consisting solely of negligible weights. The spatial floors demand distributed guidance while permitting the systematic abstention that disqualified the earlier dense-prior design. The accuracy margins demand a useful cap signal and bounded changes elsewhere. This offline gate cannot establish that guidance will improve depth or cap placement.

## Conditional scientific design

If admitted, prepare one guided T-A history to 50k against the authenticated historical T-A 50k control. Use the original 300k learning-rate horizon, seeds, optimizer, native losses and frozen appearance. Add only a signed angular loss on the existing normalized SDF gradient moment with detached inner rendering weights. Use the Gate 37-derived .005 peak with a cosine decay from zero-based step 1,000 through the interval ending before step 20,000. Divide confidence-weighted residuals by the number of eligible rays so low confidence attenuates the loss even for uniformly uncertain batches. Empty batches contribute zero. No opacity term or extra SDF queries. Retain the existing 1k initialization/parity check, 5k/15k/30k/50k captures and intrinsic-screen geometry metrics and non-harm guardrails. Native GPU execution requires separate approval. The supervision depends on a completed 50k proxy plus archived StableNormal inference and CPU fusion. This is a second-pass experiment even though training starts from the original initialization.

## Prepared execution

All sparse CPU checks passed. The [CPU results and target seal](../results/anisotropic_geometry/smoothcylinder-consensus-screen-v1/RESULTS.md) bind the exact camera order, raster and world-normal values. Preserve original T-A as the 50k comparator and keep the intrinsic V2 result as a negative ablation.

The launcher stages the admitted numeric target array and seal and mounts them read-only only for training. The worker receives neither fitting reference depth nor the offline scores. It uses exact row-major recovery from the authenticated pixel-center intrinsics. The hook introduces no additional SDF forwards, random draws or optimizer parameters. Record actual target-bearing and renderer-eligible ray counts, effective confidence exposure and orientation objective alongside native training logs. Require exact T-A initialization and 1k network fingerprints and main ray and CUDA RNG parity with the archived control. Report CPU RNG differences if observed. Apply the unchanged held geometry policy and the intrinsic screen's validation PSNR and regional recall non-harm guards.

The native work ceiling is one 50k history, 25.6M training rays, ten native validations, one fresh 1k checkpoint roundtrip and four fresh checkpoint reads for extraction. Capture and score the prescribed 5k, 15k, 30k and 50k meshes using both existing extraction policies. The CPU scorer is capped at 58.32M primary rays. Estimated wall time is about two hours on one A100 based on the historical screens; the inherited complete watchdog is nine hours. No reference generation, extra histories, retries or continuation beyond 50k.

- Freeze `docs/protocols/SMOOTHCYLINDER_CONSENSUS_SCREEN_V1.freeze.json`
- Fresh output `/home/isavand/paper/evidence/smoothcylinder-consensus-screen-v1-fefe5acf7438470d83adfadecd5affa2`
- CPU target seal SHA-256 `db7735f4369514d0f26b379db941ac48bd8377a1e8c531a2a003a347be6dd776`

After separate approval of the exact commit and freeze, use the clean checkout and the tracked persistent launcher.

```bash
export SMOOTHCYLINDER_CONSENSUS_AUTH=/home/isavand/paper/evidence/smoothcylinder-consensus-screen-v1-authorization.json
/home/isavand/farima/bin/python3 -B - <<'PY'
import os
import subprocess
from pathlib import Path
from experiments import run_smoothcylinder_consensus as p

digest = p.g.digest(p.ROOT/p.FREEZE)
commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
p.g.write(Path(os.environ['SMOOTHCYLINDER_CONSENSUS_AUTH']),
          p.authorization(p.load_plan(digest), commit, digest))
PY
bash experiments/run_smoothcylinder_consensus.sh
```
