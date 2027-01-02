#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 ]]; then
    printf 'Usage: %s /absolute/path/to/authorization.json\n' "$0" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
ulimit -v 16777216
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/smoothcylinder-stereo-matplotlib
out=/home/isavand/paper/evidence/smoothcylinder-stereo-feasibility-v1-71d15b03217046f8a3a4495d7cbaf62e
test ! -e "$out" && test ! -L "$out" || exit 2
set +e
timeout --foreground --signal=TERM --kill-after=30s 3600s taskset -c 0-3 \
    /home/isavand/farima/bin/python3 -B -m experiments.run_smoothcylinder_stereo "$1"
code=$?
set -e
if [[ -d $out && ! -L $out ]]; then
    (set -o noclobber; printf '%s\n' "$code" > "$out/host-exit-code.txt")
fi
exit "$code"
