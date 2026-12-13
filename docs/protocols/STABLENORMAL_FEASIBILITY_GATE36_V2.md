# Gate 36 V2 — Scoped RNG and replay-first feasibility

**FIX AND PROCEED** with one separately authorized batch. V1 completed 31 forwards and saved 30 predictions before failing exact replay. Its freeze, authorization, outputs and failure report remain historical evidence. V2 uses a fresh output directory and a newly generated 30-image inventory. [V1 failure record](../results/publication_gate36/failed-v1/RESULTS.md)

## RNG binding

The pinned full pipeline draws its starting latent from the explicit generator and hands that latent to YOSO. The official heuristic scheduler also draws from the default stream through `torch.randn_like` on refinement steps 1–4 of the frozen ten-step run. The positive-eta variance path is inactive at the default eta of zero. The inspected VAE encoding uses its distribution mode, the networks run in evaluation mode, and the scheduler rebuilds its timestep state per case. The source inspection found no active Python or NumPy random draw in this inference path. [Pinned full pipeline](https://github.com/Stable-X/StableNormal/blob/594b934630ab3bc71f35c77d14ec7feb98480cd0/stablenormal/pipeline_stablenormal.py) · [Pinned heuristic scheduler](https://github.com/Stable-X/StableNormal/blob/594b934630ab3bc71f35c77d14ec7feb98480cd0/stablenormal/scheduler/heuristics_ddimsampler.py#L189-L212)

The adapter uses `torch.random.fork_rng` to scope the default CPU and selected CUDA streams, seeds them alongside the explicit generator with `6033 + camera_id`, and restores the surrounding streams on exit. Corresponding Bell L0/L1 inputs share the same seed. The official source and scheduler arithmetic, pinned weights, preprocessing, ten refinement steps, FP16, 768 processing edge and ensemble size one remain as frozen in V1.

## Conditional execution

1. Infer Bell camera 0 L0 and save its model-coordinate vectors and validity mask in the scientific inventory.
2. Repeat that case with the same scoped seed. Save the separate replay array and a hash-bound receipt before enforcing exact vector and mask equality. The receipt includes differing components and pixels, mask disagreements, maximum absolute component difference and common-valid angular statistics. Both calls have timing and peak-memory records.
3. On exact agreement, keep the first prediction and infer the remaining 29 images. The CPU phase independently verifies the replay receipt and arrays before running the existing Bear and Bell evaluator. On mismatch, the launcher stops after two calls with the saved evidence and a nonzero exit record.

The existing signed normal conversion, validity support, scan/mesh comparisons, regional definitions, visibility tests and fitting-only Bell cohorts apply unchanged. The frozen primary conversion negates the three model-coordinate axes before applying the world rotation. StableNormal's maintainer describes left/up/toward axes while DSINE documents a right-handed convention. An independent pinned FastForks Turbo adapter uses the same YOSO model and negates all three axes, with a reproducible golden export procedure. This corroborates the Turbo conversion. The full refinement output lacks an independent calibrated convention witness, so absolute angular scores remain provisional if that uncertainty persists. The raw model-coordinate arrays remain available for later CPU rescoring. [StableNormal maintainer note](https://github.com/Stable-X/StableNormal/issues/18) · [DSINE convention](https://github.com/baegwangbin/DSINE#about-the-coordinate-system) · [Independent Turbo adapter](https://github.com/kleinicke/fastforks/blob/0d6d8b0a45648665f2cb63c26e6ec2737ec8403a/src/fastforks/depth/models/stablenormal/model.py#L10-L12) · [Golden export procedure](https://github.com/kleinicke/fastforks/blob/0d6d8b0a45648665f2cb63c26e6ec2737ec8403a/tools/golden/stablenormal.py#L1-L31)

## Exact execution proposal

| Item | Frozen identity or bound |
| --- | --- |
| Protocol | `stablenormal-feasibility-gate36-v2` |
| Source | Clean published commit containing this freeze |
| Freeze | `docs/protocols/STABLENORMAL_FEASIBILITY_GATE36_V2.freeze.json` |
| SHA-256 | `6055fb8512d5d1b1d257fe061339cd007aacc8f4da87f1b9dc9a235d61d396e5` |
| Fresh output | `/home/isavand/paper/evidence/stablenormal-feasibility-gate36-v2-094b40a81bea4b08ba145e0d4bfb5004` |
| GPU | One idle A100 80 GB PCIe, GPU 0, 40% Torch allocator fraction, at most 31 inference calls |
| CPU evaluation | Four threads, 23,592,960 Bear closest-hit slots, saved Bell primary hits and up to 9,216 mutual-visibility rays |
| Watchdogs and storage | 3,600 s prediction and 3,600 s evaluation, each with 30 s kill grace. 1 GiB output cap |
| Excluded work | Zero optimization updates, historical checkpoint reads, independent reference renders or automatic retries |

After separate approval, create the one-launch authorization in the exact clean checkout and execute the tracked launcher in a persistent tmux pane. The launcher saves the authorization, freeze, phase consoles, host timing and exit code. The only model-weight access is the pinned local inference inventory used by V1. [Inherited assets and evaluation definitions](STABLENORMAL_FEASIBILITY_GATE36_V1.md)

```bash
export GATE36_V2_COMMIT='<approved full commit>'
export GATE36_V2_FREEZE_SHA256='6055fb8512d5d1b1d257fe061339cd007aacc8f4da87f1b9dc9a235d61d396e5'
export GATE36_V2_AUTH='/home/isavand/paper/evidence/stablenormal-feasibility-gate36-v2-094b40a81bea4b08ba145e0d4bfb5004-authorization.json'
/home/isavand/paper/evidence/stablenormal-gate36-assets-v1/venv/bin/python3 -B - <<'PY'
import os
from benchmarks.bell_nero_gate29 import write
from experiments.stablenormal_gate36_v2 import authorization, plan

sha = os.environ['GATE36_V2_FREEZE_SHA256']
write(os.environ['GATE36_V2_AUTH'], authorization(plan(sha), os.environ['GATE36_V2_COMMIT'], sha))
PY
bash experiments/run_stablenormal_gate36_v2.sh
```

Seven focused V2 CPU checks and five inherited CPU checks passed. They cover explicit and default stream parity with intervening draws, selected-device restoration on exception using CPU generator stand-ins, durable replay evidence, 31-call and 2-call branches, foreign execution rejection, failure telemetry and CLI preflight wiring. The inherited test that assumes the V1 output is unused was deselected because V1 consumed that path. File-only checks matched the staged model and input identities and runtime metadata. GPU replay and scientific scoring remain pending authorization.
