#!/usr/bin/env bash
# Stage II uses the authenticated independently persistent Gate 29 lifecycle.
set -euo pipefail
entry=experiments/bell_nero_gate30.py
freeze=docs/protocols/BELL_OFFICIAL_NERO_STAGE2_GATE30_V1.freeze.json
if [[ $# -eq 0 ]]; then
    : "${BELL_NERO_GATE30_AUTH:?}"
    source="$(cd "$(dirname "$0")/.." && pwd -P)"
    cd "$source"
    test "$(id -u)" -ne 0
    commit="$(git rev-parse HEAD)"
    sha="$(sha256sum "$freeze" | cut -d' ' -f1)"
    auth="$(realpath "$BELL_NERO_GATE30_AUTH")"
    auth_sha="$(sha256sum "$auth" | cut -d' ' -f1)"
    server="$(tmux display-message -p '#{pid}')"
    read -r ppid tty < <(ps -o ppid=,tty= -p "$server")
    test "$ppid" = 1 && test "$tty" = '?'
    test "$(cat "/proc/$server/cgroup")" != "$(cat "/proc/$$/cgroup")"
    settings="$(python3 -B "$entry" preflight --commit "$commit" --freeze-sha256 "$sha" \
        --authorization-sha256 "$auth_sha" --authorization "$auth")"
    mapfile -t lines <<< "$settings"
    test "${#lines[@]}" -eq 7
    out=${lines[0]}
    mkdir "$out"
    cp "$freeze" "$out/freeze.json"
    cp "$auth" "$out/authorization.json"
    test "$(sha256sum "$out/authorization.json" | cut -d' ' -f1)" = "$auth_sha"
    tmux new-session -d -s "$(basename "$out")" \
        timeout --foreground --signal=TERM --kill-after=30s 192000s bash "$source/experiments/run_bell_nero_gate30.sh" \
        --bounded "$source" "$out" "$server" "$commit" "$sha" "$auth_sha"
    printf 'Gate 30 host log %s\n' "$out/host-console.txt"
    exit
fi

test "$#" -eq 7 && test "$1" = --bounded
source=$2 out=$3 server=$4 commit=$5 sha=$6 auth_sha=$7
cd "$source"
exec >>"$out/host-console.txt" 2>&1
test "$commit" = "$(git rev-parse HEAD)"
test "$sha" = "$(sha256sum "$out/freeze.json" | cut -d' ' -f1)"
test "$auth_sha" = "$(sha256sum "$out/authorization.json" | cut -d' ' -f1)"
session=${TMUX#*,}
test "${session%%,*}" = "$server"
printf '%s\n' "$server" >"$out/tmux-server.pid"
name="$(basename "$out")"
owner=nerofactor.bell-official-nero-gate30
owned_phase=
cleanup_owned() {
    if test -n "$owned_phase"; then
        local container existing label
        container="$name-$owned_phase"
        existing="$(docker ps -aq --filter "name=^/$container$")" || return
        if test -n "$existing"; then
            label="$(docker inspect --format '{{ index .Config.Labels "nerofactor.bell-official-nero-gate30" }}' "$existing")" || return
            test "$label" = "$name" || return
            docker rm --force "$existing" >>"$out/cleanup.txt" 2>&1 || return
        fi
        existing="$(docker ps -aq --filter "name=^/$container$")" || return
        test -z "$existing" || return
        printf 'absent\n' >"$out/$owned_phase-container-absent.txt"
    fi
}
finalize_host() {
    local code=$?
    cleanup_owned || code=125
    printf '%s\n' "$code" >"$out/host-exit-code.txt"
    exit "$code"
}
trap finalize_host EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

args=(--commit "$commit" --freeze-sha256 "$sha" --authorization-sha256 "$auth_sha")
settings="$(python3 -B "$entry" stage "${args[@]}")"
mapfile -t lines <<< "$settings"
test "${#lines[@]}" -eq 7 && test "${lines[0]}" = "$out"
image=${lines[1]} rgb=${lines[2]} jit=${lines[3]} acquisition=${lines[4]} oracle=${lines[5]}
gate23=${lines[6]}
test "$(docker image inspect --format '{{.Id}}' "$image")" = "$image"
test "$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)" = 'NVIDIA A100 80GB PCIe'
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
for label in "$owner" nerofactor.bell-official-nero-gate29 nerofactor.bell-mask-gate25 nerofactor.bell-tensor-gate24 nerofactor.bell-practical-gate22 nerofactor.bell-geometry; do
    test -z "$(docker ps -q --filter "label=$label")"
done
printf '%s\n' "$image" >"$out/image-id.txt"

launch() {
    local phase=$1 outer=$2 inner=$3 source_code=$4 mountpoint=$5 code=0
    shift 5
    mkdir "$out/$phase"
    owned_phase=$phase
    timeout --foreground --signal=TERM --kill-after=30s "${outer}s" \
        docker run --rm --pull=never --init --cidfile "$out/$phase-container.cid" \
        --name "$name-$phase" --label "$owner=$name" \
        --user "$(id -u):$(id -g)" --gpus device=0 --network none --read-only --cap-drop ALL \
        --security-opt no-new-privileges:true --memory 128g --memory-swap 128g --cpus 4 --pids-limit 256 \
        --shm-size 4g --ulimit core=0 --tmpfs /tmp:rw,nosuid,nodev,noexec,size=512m \
        --env MAX_JOBS=4 --env TORCH_EXTENSIONS_DIR=/outputs/torch_extensions \
        --env HOME=/tmp --env XDG_CACHE_HOME=/tmp --env OMP_NUM_THREADS=4 --env MKL_NUM_THREADS=4 \
        --env OPENBLAS_NUM_THREADS=4 --env PYTHONDONTWRITEBYTECODE=1 \
        --mount "type=bind,src=$source_code,dst=$mountpoint,readonly" \
        --mount "type=bind,src=$out/official,dst=/inputs/official,readonly" \
        --mount "type=bind,src=$out/stage2-mesh.ply,dst=/inputs/mesh.ply,readonly" \
        --mount "type=bind,src=$out/authorization.json,dst=/authorization.json,readonly" \
        --mount "type=bind,src=$out/$phase,dst=/outputs" \
        --mount "type=bind,src=$jit,dst=/inputs/jit,readonly" "$@" \
        --workdir "$mountpoint" --entrypoint /usr/bin/timeout "$image" --signal=TERM --kill-after=30s "${inner}s" \
        /usr/bin/python3 -I -B "$mountpoint/$entry" "$phase" "${args[@]}" \
        >"$out/$phase-console.txt" 2>&1 || code=$?
    printf '%s\n' "$code" >"$out/$phase-exit-code.txt"
    cleanup_owned
    owned_phase=
    if test "$code" -ne 0; then
        tail -n 36 "$out/$phase-console.txt" >&2
        return "$code"
    fi
}

launch train 129600 129540 "$out/worker" /worker \
    --mount "type=bind,src=$rgb,dst=/inputs/training,readonly"
for step in 10000 100000; do
    launch "held-$step" 28800 28740 "$source" /workspace \
        --mount "type=bind,src=$out/train,dst=/inputs/training-result,readonly" \
        --mount "type=bind,src=$acquisition,dst=/inputs/acquisition,readonly" \
        --mount "type=bind,src=$oracle,dst=/inputs/oracle,readonly" \
        --mount "type=bind,src=$gate23/Final-Ambient-Joint/step-10000/illumination.npz,dst=/inputs/gate23/Final-Ambient-Joint/step-10000/illumination.npz,readonly"
done
code=0
timeout --foreground --signal=TERM --kill-after=30s 3600s python3 -B "$entry" verify "${args[@]}" \
    >"$out/verify-console.txt" 2>&1 || code=$?
printf '%s\n' "$code" >"$out/verify-exit-code.txt"
if test "$code" -ne 0; then
    tail -n 36 "$out/verify-console.txt" >&2
    exit "$code"
fi
