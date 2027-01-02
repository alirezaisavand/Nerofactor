#!/usr/bin/env bash
set -euo pipefail
test "$#" = 1
cd "$(dirname "$0")/.."
out=/home/isavand/paper/evidence/donut-geometry-matched-acquisition-v1-e25363fd1dbd4f7eae4c56f8ca450137
test ! -e "$out" && test ! -L "$out" || exit 2
ulimit -v 67108864
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set +e
timeout --foreground --signal=TERM --kill-after=30s 172800s taskset -c 0-15 \
    /home/isavand/farima/bin/python3 -B -m experiments.donut_geometry_acquisition "$1"
code=$?
set -e
if [[ -d $out && ! -L $out ]]; then
    (set -o noclobber; printf '%s\n' "$code" > "$out/host-exit-code.txt")
fi
exit "$code"
