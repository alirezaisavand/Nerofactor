#!/usr/bin/env bash
# Invoke from a persistent tmux pane after the exact Gate 36 V2 approval and weight staging.
set -euo pipefail
: "${GATE36_V2_AUTH:?}"
: "${GATE36_V2_COMMIT:?}"
: "${GATE36_V2_FREEZE_SHA256:?}"
root="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$root"
python=/home/isavand/paper/evidence/stablenormal-gate36-assets-v1/venv/bin/python3
auth="$(realpath "$GATE36_V2_AUTH")"
args=(--commit "$GATE36_V2_COMMIT" --freeze-sha256 "$GATE36_V2_FREEZE_SHA256")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XFORMERS_DISABLED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
entry=experiments/stablenormal_gate36_v2.py
out="$("$python" -B "$entry" preflight "${args[@]}" --authorization "$auth")"
test "$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)" = 'NVIDIA A100 80GB PCIe'
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
mkdir "$out"
record_exit() { printf '%s\n' "$?" > "$out/exit-code.txt"; }
trap record_exit EXIT
cp "$auth" "$out/authorization.json"
cp docs/protocols/STABLENORMAL_FEASIBILITY_GATE36_V2.freeze.json "$out/freeze.json"
export MPLCONFIGDIR="$out/matplotlib"
CUDA_VISIBLE_DEVICES=0 /usr/bin/time -v -o "$out/predict-time.txt" timeout --foreground --signal=TERM --kill-after=30s 3600s \
    "$python" -B "$entry" predict "${args[@]}" --authorization "$out/authorization.json" >"$out/predict-console.txt" 2>&1
CUDA_VISIBLE_DEVICES='' /usr/bin/time -v -o "$out/evaluate-time.txt" timeout --foreground --signal=TERM --kill-after=30s 3600s \
    "$python" -B "$entry" evaluate "${args[@]}" --authorization "$out/authorization.json" >"$out/evaluate-console.txt" 2>&1
