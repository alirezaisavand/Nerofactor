#!/usr/bin/env bash
# Run in a detached tmux session after exact targeted-mask approval.
set -euo pipefail
: "${BEAR_GATE31_TARGETED_AUTH:?}"
cd "$(dirname "$0")/.."
freeze=docs/protocols/BEAR_GATE31_TARGETED_MASKS_V1.freeze.json
entry=tools/bear_gate31_targeted_masks.py
python=/home/isavand/anaconda3/envs/sam2/bin/python
args=(--commit "$(git rev-parse HEAD)" --freeze-sha256 "$(sha256sum "$freeze" | cut -d' ' -f1)"
      --authorization "$(realpath "$BEAR_GATE31_TARGETED_AUTH")")
out="$("$python" -B "$entry" preflight "${args[@]}")"
occupants="$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
test -z "$occupants"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
# TERM at 590 plus at most 10 seconds of kill grace is a 600-second maximum.
code=0
(set -o noclobber; exec timeout --foreground --signal=TERM --kill-after=10s 590s "$python" -B "$entry" infer "${args[@]}" >"$out-console.txt" 2>&1) || code=$?
(set -o noclobber; printf '%s\n' "$code" >"$out-exit-code.txt")
exit "$code"
