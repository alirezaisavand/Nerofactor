#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd -P)"
body="$(/home/isavand/farima/bin/python3 -B "$root/experiments/run_smoothcylinder_intrinsic.py" launcher)"
exec bash -c "$body" "$root/experiments/run_smoothcylinder_intrinsic.sh" "$@"
