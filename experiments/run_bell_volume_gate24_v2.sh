#!/usr/bin/env bash
set -euo pipefail
source="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$source"
entry=experiments/bell_volume_gate24_v2.py
frozen=docs/protocols/BELL_VOLUME_DIAGNOSTIC_GATE24_V2.freeze.json
commit="$(git rev-parse HEAD)"
sha="$(sha256sum "$frozen" | cut -d' ' -f1)"
test -z "$(git status --porcelain)"
test "$(id -u)" -ne 0

if [[ $# -eq 0 ]]; then
    : "${BELL_VOLUME_GATE24_V2_AUTH:?}"
    auth="$(realpath "$BELL_VOLUME_GATE24_V2_AUTH")"
    auth_sha="$(sha256sum "$auth" | cut -d' ' -f1)"
    server="$(tmux display-message -p '#{pid}')"
    read -r parent tty < <(ps -o ppid=,tty= -p "$server")
    test "$parent" = 1 && test "$tty" = '?'
    test "$(cat "/proc/$server/cgroup")" != "$(cat "/proc/$$/cgroup")"
    output="$(python3 -B "$entry" preflight --commit "$commit" --freeze-sha256 "$sha" \
             --authorization-sha256 "$auth_sha" --authorization "$auth")"
    mkdir "$output"
    cp "$auth" "$output/authorization.json"
    cp "$frozen" "$output/freeze.json"
    test "$(sha256sum "$output/authorization.json" | cut -d' ' -f1)" = "$auth_sha"
    tmux new-session -d -s "$(basename "$output")" \
      timeout --foreground --signal=TERM --kill-after=30s 1170s \
      bash "$source/experiments/run_bell_volume_gate24_v2.sh" --bounded "$output" "$server"
    printf 'Gate 24 volume diagnostic host log %s\n' "$output/host-console.txt"
    exit
fi

test "$#" -eq 3 && test "$1" = --bounded
output=$2 expected_server=$3
session=${TMUX#*,}
test "${session%%,*}" = "$expected_server"
exec >>"$output/host-console.txt" 2>&1
printf '%s\n' "$expected_server" >"$output/tmux-server.pid"
opts=(--commit "$commit" --freeze-sha256 "$sha" --authorization-sha256 "$(sha256sum "$output/authorization.json" | cut -d' ' -f1)" --authorization "$output/authorization.json")
current=
owned_case=
cleanup() {
    if [[ -n "$current" ]]; then
        local found actual
        found="$(docker ps -aq --filter "name=^/$current$")" || return
        if [[ -n "$found" ]]; then
            actual="$(docker inspect --format '{{ index .Config.Labels "nerofactor.bell-volume-gate24" }}' "$found")" || return
            test "$actual" = "$(basename "$output")" || return
            docker rm --force "$found" || return
        fi
        found="$(docker ps -aq --filter "name=^/$current$")" || return
        test -z "$found" || return
        printf 'absent\n' >"$owned_case/container-absent.txt"
    fi
}
trap 'rc=$?; cleanup || rc=1; printf "%s\n" "$rc" >"$output/host-exit-code.txt"; exit "$rc"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
test "$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)" = 'NVIDIA A100 80GB PCIe'
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
for label in nerofactor.bell-volume-gate24 nerofactor.bell-mask-gate25 nerofactor.bell-tensor-gate24 nerofactor.bell-geometry; do
    test -z "$(docker ps -q --filter "label=$label")"
done
for case_id in g22-15k g24-15k g22-300k g24-300k; do
    config="$(python3 -B "$entry" case-settings --case "$case_id" "${opts[@]}")"
    mapfile -t paths <<< "$config"
    test "${#paths[@]}" -eq 5
    image=${paths[0]}
    test "$(docker image inspect --format '{{.Id}}' "$image")" = "$image"
    owned_case="$output/$case_id"
    mkdir "$owned_case"
    current="$(basename "$output")-$case_id"
    rc=0
    timeout --foreground --signal=TERM --kill-after=30s 220s \
      docker run --rm --init --pull=never --name "$current" --cidfile "$owned_case/container.cid" \
        --label "nerofactor.bell-volume-gate24=$(basename "$output")" --user "$(id -u):$(id -g)" \
        --gpus device=0 --network none --read-only --cap-drop ALL --security-opt no-new-privileges:true \
        --cpus 4 --memory 64g --memory-swap 64g --pids-limit 128 --shm-size 2g --ulimit core=0 \
        --tmpfs /tmp:rw,nosuid,nodev,noexec,size=512m --env HOME=/tmp --env XDG_CACHE_HOME=/tmp \
        --env MAX_JOBS=4 --env OMP_NUM_THREADS=4 --env MKL_NUM_THREADS=4 --env OPENBLAS_NUM_THREADS=4 \
        --env TORCH_EXTENSIONS_DIR=/outputs/torch_extensions \
        --mount "type=bind,src=$source,dst=/workspace,readonly" \
        --mount "type=bind,src=$owned_case,dst=/outputs" \
        --mount "type=bind,src=$output/authorization.json,dst=/authorization.json,readonly" \
        --mount "type=bind,src=${paths[1]},dst=/inputs/jit,readonly" \
        --mount "type=bind,src=${paths[2]},dst=/inputs/model.pth,readonly" \
        --mount "type=bind,src=${paths[3]},dst=/inputs/calibration.npz,readonly" \
        --mount "type=bind,src=${paths[4]},dst=/inputs/rays.npz,readonly" \
        --workdir /workspace --entrypoint /usr/bin/timeout "$image" --signal=TERM --kill-after=15s 200s \
        /usr/bin/python3 -I -B "/workspace/$entry" native --case "$case_id" "${opts[@]}" \
        >"$owned_case/console.txt" 2>&1 || rc=$?
    printf '%s\n' "$rc" >"$owned_case/exit-code.txt"
    cleanup
    current=
    test "$(du -sb "$output" | cut -f1)" -le 268435456
    if [[ "$rc" -ne 0 ]]; then
        tail -n 40 "$owned_case/console.txt"
        exit "$rc"
    fi
done
rc=0
timeout --foreground --signal=TERM --kill-after=15s 240s python3 -B "$entry" verify "${opts[@]}" || rc=$?
printf '%s\n' "$rc" >"$output/verify-exit-code.txt"
test "$(du -sb "$output" | cut -f1)" -le 268435456
exit "$rc"
