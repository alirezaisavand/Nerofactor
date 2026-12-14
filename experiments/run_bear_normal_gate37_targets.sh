#!/usr/bin/env bash
# Run in a persistent tmux pane with the exact approved Gate 37 target authorization.
set -euo pipefail
: "${BEAR_GATE37_TARGET_AUTH:?}"
test -n "${TMUX:-}"
cd "$(dirname "$0")/.."
entry=experiments/bear_normal_gate37.py
freeze=docs/protocols/BEAR_NORMAL_GUIDANCE_GATE37_V4.freeze.json
python=/home/isavand/paper/evidence/stablenormal-gate36-assets-v1/venv/bin/python3
auth="$(realpath "$BEAR_GATE37_TARGET_AUTH")"
commit="$(git rev-parse HEAD)"
sha="$(sha256sum "$freeze" | cut -d' ' -f1)"
auth_sha="$(sha256sum "$auth" | cut -d' ' -f1)"
args=(--commit "$commit" --freeze-sha256 "$sha" --authorization-sha256 "$auth_sha")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XFORMERS_DISABLED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
out="$(CUDA_VISIBLE_DEVICES='' "$python" -B "$entry" prediction-preflight "${args[@]}" --authorization "$auth")"
test "$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)" = 'NVIDIA A100 80GB PCIe'
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
mkdir "$out"
trap 'printf "%s\n" "$?" > "$out/exit-code.txt"' EXIT
cp "$freeze" "$out/freeze.json"
cp "$auth" "$out/authorization.json"
export MPLCONFIGDIR="$out/matplotlib"
CUDA_VISIBLE_DEVICES=0 /usr/bin/time -v -o "$out/predict-time.txt" timeout --foreground --signal=TERM --kill-after=30s 3600s \
    "$python" -B "$entry" predict "${args[@]}" >"$out/predict-console.txt" 2>&1
