#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SPHERE_PAIR_AUTH:?Supply the externally approved acquisition record}"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
unset OCIO PYTHONPATH BLENDER_SYSTEM_SCRIPTS BLENDER_USER_SCRIPTS BLENDER_SYSTEM_DATAFILES
ulimit -v 67108864
exec timeout --signal=TERM --kill-after=30s 172800s taskset -c 0-15 \
    /home/isavand/farima/bin/python3 -m experiments.acquire_sphere_pair
