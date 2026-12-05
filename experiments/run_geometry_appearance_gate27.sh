#!/usr/bin/env bash
set -euo pipefail
source="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$source"
entry=experiments/geometry_appearance_gate27.py
freeze=docs/protocols/GEOMETRY_APPEARANCE_GATE27_V1.freeze.json
commit="$(git rev-parse HEAD)"
sha="$(sha256sum "$freeze" | cut -d' ' -f1)"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4

if [[ $# -eq 0 ]]; then
    : "${GATE27_AUTH:?}"
    auth="$(realpath "$GATE27_AUTH")"
    auth_sha="$(sha256sum "$auth" | cut -d' ' -f1)"
    server="$(tmux display-message -p '#{pid}')"
    read -r parent tty < <(ps -o ppid=,tty= -p "$server")
    test "$parent" = 1 && test "$tty" = '?'
    test "$(cat "/proc/$server/cgroup")" != "$(cat "/proc/$$/cgroup")"
    output="$(python3 -I -B "$entry" preflight --commit "$commit" --freeze "$sha" --auth "$auth" --auth-sha256 "$auth_sha")"
    mkdir "$output"
    cp "$freeze" "$output/freeze.json"
    cp "$auth" "$output/authorization.json"
    test "$(sha256sum "$output/authorization.json" | cut -d' ' -f1)" = "$auth_sha"
    tmux new-session -d -s "$(basename "$output")" \
        timeout --signal=TERM --kill-after=30s 1770s bash "$source/experiments/run_geometry_appearance_gate27.sh" \
        --bounded "$output" "$server" "$commit" "$sha" "$auth_sha"
    printf 'Gate 27 host log %s\n' "$output/host-console.txt"
    exit
fi

test "$#" -eq 6 && test "$1" = --bounded
output=$2 server=$3 approved_commit=$4 approved_sha=$5 auth_sha=$6
test "$commit" = "$approved_commit" && test "$sha" = "$approved_sha"
session=${TMUX#*,}
test "${session%%,*}" = "$server"
exec >>"$output/host-console.txt" 2>&1
trap 'code=$?; printf "%s\n" "$code" >"$output/host-exit-code.txt"; exit "$code"' EXIT
trap 'exit 143' TERM
printf '%s\n' "$server" >"$output/tmux-server.pid"
ulimit -v 12582912
cpus="$(python3 -I -B -c 'import os; a=sorted(os.sched_getaffinity(0)); assert len(a)>=4; print(",".join(map(str,a[:4])))')"
taskset -c "$cpus" python3 -I -B "$entry" run --commit "$commit" --freeze "$sha" \
    --auth "$output/authorization.json" --auth-sha256 "$auth_sha"
