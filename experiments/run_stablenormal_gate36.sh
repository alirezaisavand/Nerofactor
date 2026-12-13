#!/usr/bin/env bash
# Invoke from a persistent tmux pane after the exact Gate 36 approval and weight staging.
set -euo pipefail
: "${GATE36_AUTH:?}"
: "${GATE36_COMMIT:?}"
: "${GATE36_FREEZE_SHA256:?}"
root="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$root"
python=/home/isavand/paper/evidence/stablenormal-gate36-assets-v1/venv/bin/python3
auth="$(realpath "$GATE36_AUTH")"
args=(--commit "$GATE36_COMMIT" --freeze-sha256 "$GATE36_FREEZE_SHA256")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XFORMERS_DISABLED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
entry=experiments/stablenormal_gate36.py
out="$("$python" -B "$entry" preflight "${args[@]}" --authorization "$auth")"
test "$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)" = 'NVIDIA A100 80GB PCIe'
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
mkdir "$out"
cp "$auth" "$out/authorization.json"
cp docs/protocols/STABLENORMAL_FEASIBILITY_GATE36_V1.freeze.json "$out/freeze.json"
record_exit() { printf '%s\n' "$?" > "$out/exit-code.txt"; }
trap record_exit EXIT
export MPLCONFIGDIR="$out/matplotlib"
CUDA_VISIBLE_DEVICES=0 timeout --foreground --signal=TERM --kill-after=30s 3600s     "$python" -B "$entry" predict "${args[@]}" --authorization "$out/authorization.json" >"$out/predict-console.txt" 2>&1
CUDA_VISIBLE_DEVICES='' timeout --foreground --signal=TERM --kill-after=30s 3600s     "$python" -B "$entry" evaluate "${args[@]}" --authorization "$out/authorization.json" >"$out/evaluate-console.txt" 2>&1
