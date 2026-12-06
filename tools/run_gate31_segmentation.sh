#!/usr/bin/env bash
# Run from a persistent host tmux shell after exact approval.
set -euo pipefail
: "${GATE31_SEGMENTATION_AUTH:?}"
cd "$(dirname "$0")/.."
freeze=docs/protocols/MULTIVIEW_SEGMENTATION_GATE31_V1.freeze.json
entry=tools/gate31_segmentation_batch.py
python=/home/isavand/anaconda3/envs/sam2/bin/python
args=(--commit "$(git rev-parse HEAD)" --freeze-sha256 "$(sha256sum "$freeze" | cut -d' ' -f1)"
      --authorization "$(realpath "$GATE31_SEGMENTATION_AUTH")")
out="$("$python" -B "$entry" preflight "${args[@]}")"
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
child_code=0
timeout --foreground --signal=TERM --kill-after=30s 5400s "$python" -B "$entry" infer "${args[@]}" \
    >"$out-console.txt" 2>&1 || child_code=$?
printf '%s\n' "$child_code" >"$out-exit-code.txt"
exit "$child_code"
