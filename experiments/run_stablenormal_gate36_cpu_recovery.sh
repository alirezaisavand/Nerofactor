#!/usr/bin/env bash
set -euo pipefail
commit="${1:?Exact committed recovery source required}"
cd "$(dirname "$0")/.."
test "$(git rev-parse HEAD)" = "$commit"
test -z "$(git status --porcelain --untracked-files=all)"
out=/home/isavand/paper/evidence/stablenormal-feasibility-gate36-v2-cpu-eval-v1-094b40a81bea4b08ba145e0d4bfb5004
mkdir "$out"
trap 'printf "%s\n" "$?" > "$out/exit-code.txt"' EXIT
export CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export MPLCONFIGDIR="$out/matplotlib" MPLBACKEND=Agg
python=/home/isavand/paper/evidence/stablenormal-gate36-assets-v1/venv/bin/python3
/usr/bin/time -v -o "$out/evaluation-time.txt" timeout --foreground --signal=TERM --kill-after=30s 3600s \
    "$python" -B experiments/stablenormal_gate36_cpu_recovery.py "$commit" >"$out/evaluation-console.txt" 2>&1
