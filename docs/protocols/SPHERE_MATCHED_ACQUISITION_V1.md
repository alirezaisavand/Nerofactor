# Sphere matched acquisition v1 · execution proposal only

**Requires a separate approval of the exact published commit.** Authorize one CPU acquisition under `sphere-matched-acquisition-v1`, [freeze](SPHERE_MATCHED_ACQUISITION_V1.freeze.json) SHA-256 `681a2428b94b68b37a149a11782b0bb90dd3d7f9ede1bbd57d5a9d6a08f5dce4`. [Phase 1 evidence](../results/anisotropic_geometry/phase1/RESULTS.md)

- Fresh output `/home/isavand/paper/evidence/sphere-matched-v1-63d57532cf944179ba3cdf2f92575614`. Preserve any failure. No retries or resume.
- Blender 4.5.16 LTS `3f6797307da5`, exact external backup, HDR, exporter archive, evaluated mesh, color management and archived poses as hashed. No add-on execution. Use the saved Track To camera at frame i with translation from JSON row i. Require c2w agreement to 2e−6. Require unchanged scene and evaluated arrays before the first capture.
- CPU Cycles, native 1080², 4,096 maximum samples, adaptive threshold .01, OIDN, AgX sRGB RGBA8 with verified opaque alpha. Preserve saved bounces, lighting, indirect clamp and display settings. Alternate I then A at each camera. Only change the Principled Anisotropic input. Seed 0 for both. Adaptive path counts can differ.
- 200 primary images plus 18 precision controls. Use seed 1 for both materials on the nine predefined elevation order statistics of the 89 fitting cameras. Never average the controls into the targets. At most 218 calls and 1,041,511,219,200 pixel-sample slots. CPU affinity 0–15, 64 GiB virtual address limit per process, 8 GiB outputs, 172,800 seconds and 30 seconds kill grace. Historical metadata totals 17,305 s per 100 frames on an unidentified host. This is a budget comparison, not a runtime guarantee.
- Zero optimization, model inference, checkpoint reads or other captures. Record each original PNG and receipt, then file-only checks and SHA-256 seal. Stage only RGB and numeric calibration for each later N worker. Camera 5 is validation, multiples of ten are held. All other IDs 1–100 are fitting. Exclude the separate nominal 250-pose sequence.
- At the 9 repeat views measure each channel’s RMS of (A−I)₁ − (A−I)₀ on projected support divided by √2. Use the largest estimate per channel. Require ≤3 codes and ≤2 codes background A–I RMS per fitting camera/channel outside radius 360 pixels. These engineering checks measure repeat variation and gross background mismatch. Adaptive and denoiser bias may persist.
- In ≥45 fitting views require ≥10% of foreground hits above both two codes and three times that channel’s noise estimate in some channel. Preserve failures as inconclusive. Report per-view channel means, rails, highlight coverage, horizontal half-peak chord and elevation. On eight projected sites profile a shared per-channel gain over visible fitting views using 3×3 patch means. This checks brightness at fixed width. Reserve a best-width nuisance fit and the damped shared light/material gradient test for later mechanism attribution. No tuning or re-rendering on a weak result.

## Exact launch after approval

Use a clean checkout of the approved publication on `feat/donut-physical-recovery-v1`. Set `APPROVED_COMMIT` to its reviewed full SHA, never an unreviewed branch tip. Run in a persistent tmux session. The authorization helper checks HEAD, the clean tree, frozen dependencies, external geometry and output freshness.

```bash
set -eu
export SPHERE_PAIR_AUTH=/home/isavand/paper/evidence/sphere-matched-v1-63d57532cf944179ba3cdf2f92575614-authorization.json
export APPROVED_COMMIT
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
/home/isavand/farima/bin/python3 - <<'PY'
import os
from pathlib import Path
from experiments.acquire_sphere_pair import authorization, write
write(Path(os.environ['SPHERE_PAIR_AUTH']), authorization(os.environ['APPROVED_COMMIT'],
      '681a2428b94b68b37a149a11782b0bb90dd3d7f9ede1bbd57d5a9d6a08f5dce4'))
PY
bash experiments/run_sphere_pair.sh
```

A successful seal authorizes no training. Review contrast, numerical uncertainty and support before a separate N-I/N-A execution request.
