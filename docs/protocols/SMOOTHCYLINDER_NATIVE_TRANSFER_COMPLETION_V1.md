# Smoothcylinder remaining endpoint extraction and scoring

**Prepared for one separate execution approval.** Both 300k histories are complete and separately admitted from saved evidence. The original batch failed in host paired verification and never began either extraction. The correction retains the original base context function before wrapping it. The remaining-work adapter validates archived receipts under their original commit, freeze and authorization; new extraction and scoring receipts use the completion identity. No historical success receipt or missing host exit record is fabricated. [Native evidence and offline admission](../results/anisotropic_geometry/smoothcylinder-native-transfer-native-complete/RESULTS.md)

- Protocol `smoothcylinder-native-transfer-completion-v1`
- [Freeze](SMOOTHCYLINDER_NATIVE_TRANSFER_COMPLETION_V1.freeze.json) SHA-256 `32bce37d88e15bca52b14cff63c8822320e6e0cb29a9a1cec26db36f10f4e38a`
- Output `/home/isavand/paper/evidence/smoothcylinder-native-transfer-completion-v1-2173c174f14a42efab6d8f4c52328c93`
- Original batch `smoothcylinder-native-transfer-v1-63e3dafeb71a43cb90ae623153a7018f`, source `e1117224faa3538444ee1f45954b47005f460c88`, freeze `ae3de137e807d2c88a39976e293f9f06bb14b54d81056cc89a9f60c7908173d0`, authorization `d7bb703b13990497b26a21087606b418206c3e2d04dfae539d4d97e338b76cae`.

Execute N-A endpoint captures first, T-A captures second, then the original CPU held evaluation. Training ran T-A first and N-A second. Comparator ordering and feature dimensions remain N-A 72 and T-A 144. Preserve the original seed, native runtime, V2 weights, extraction policies, 512³ grid, support masks, held depth calibration, qualified normal and regional evaluation procedures and final 300k decision. The original staged official and moment roots and owned training directories are reused read-only. Each evaluation container receives just its own training root, loads exactly the three retained 50k/150k/300k owned checkpoints on CPU under the existing per-load file window, checks the network fingerprint and emits both extraction policies from one SDF field per endpoint.

The workload is six owned checkpoint reads, six 512³ fields (805,306,368 field point slots total), six official and six shared-policy captures and at most 139,968,000 candidate CPU primary rays across the ten held views. Zero optimizer updates, additional validation renders, reference generation, material recovery, unauthorized checkpoint access or retries. The existing A100/4 CPU/128 GiB RAM/no-swap limits, .75 CUDA allocator fraction, 16 GiB per native phase, 4-hour CPU watchdog and 3-hour extraction watchdog per arm are retained. The combined watchdog is 37,200 seconds plus 30-second kill grace, reduced from the original 300,600-second maximum. Based on the earlier Sphere captures, expect approximately 5–15 minutes, depending on native mesh complexity. The original training work dictionary is retained only for verifying archived receipts.

The original three focused tests passed, plus four recovery tests covering the real inherited context, generated extraction and original training identity boundary, generated mixed-provenance mesh reader with a deliberately wrong endpoint signature, and launcher/authorization. Full saved-file training admission and completion preflight passed. No new extraction, model construction or GPU execution occurred during the repair.

## Execution after approval

From the exact clean approved source, create the fresh authorization using the tracked helper, then use the independently persistent tmux launcher:

```bash
set -euo pipefail
export APPROVED_COMMIT APPROVED_FREEZE
export SMOOTHCYLINDER_COMPLETION_AUTH=/home/isavand/paper/evidence/smoothcylinder-native-transfer-completion-v1-2173c174f14a42efab6d8f4c52328c93-authorization.json
/home/isavand/farima/bin/python3 -B - <<'PY'
import os
from pathlib import Path
from experiments import recover_smoothcylinder_transfer as recovery
commit = os.environ['APPROVED_COMMIT']
digest = os.environ['APPROVED_FREEZE']
recovery.transfer.base.clean(commit)
f = recovery.load_plan(digest)
recovery.g.write(Path(os.environ['SMOOTHCYLINDER_COMPLETION_AUTH']),
                 recovery.authorization(f,commit,digest))
PY
bash experiments/run_smoothcylinder_transfer_completion.sh
```

The launcher checks a fresh output and exact authorization, stops on mandatory failure, records exit codes and removes only its own containers. Preserve all partial evidence. Do not restart either training history.
