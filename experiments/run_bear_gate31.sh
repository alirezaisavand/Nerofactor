#!/usr/bin/env bash
# Bear G to A uses the existing persistent, phase-local container lifecycle.
set -euo pipefail
entry=experiments/bear_gate31.py
freeze=docs/protocols/BEAR_PRACTICAL_GATE31_V1.freeze.json
if [[ $# -eq 0 ]]; then
    : "${BEAR_GATE31_AUTH:?}"
    source="$(cd "$(dirname "$0")/.." && pwd -P)"
    cd "$source"
    test "$(id -u)" -ne 0
    commit="$(git rev-parse HEAD)"
    sha="$(sha256sum "$freeze" | cut -d' ' -f1)"
    auth="$(realpath "$BEAR_GATE31_AUTH")"
    auth_sha="$(sha256sum "$auth" | cut -d' ' -f1)"
    server="$(tmux display-message -p '#{pid}')"
    read -r ppid tty < <(ps -o ppid=,tty= -p "$server")
    test "$ppid" = 1 && test "$tty" = '?'
    test "$(cat "/proc/$server/cgroup")" != "$(cat "/proc/$$/cgroup")"
    settings="$(python3 -B "$entry" preflight --commit "$commit" --freeze-sha256 "$sha" \
        --authorization-sha256 "$auth_sha" --authorization "$auth")"
    mapfile -t lines <<< "$settings"
    test "${#lines[@]}" -eq 6
    out=${lines[0]}
    mkdir "$out"
    cp "$freeze" "$out/freeze.json"
    cp "$auth" "$out/authorization.json"
    test "$(sha256sum "$out/authorization.json" | cut -d' ' -f1)" = "$auth_sha"
    tmux new-session -d -s "$(basename "$out")" \
        timeout --foreground --signal=TERM --kill-after=30s 201600s bash "$source/experiments/run_bear_gate31.sh" \
        --bounded "$source" "$out" "$server" "$commit" "$sha" "$auth_sha"
    printf 'Gate 31 host log %s\n' "$out/host-console.txt"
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
owner=nerofactor.bear-practical-gate31
owned_phase=
cleanup_owned() {
    if test -n "$owned_phase"; then
        local container existing label
        container="$name-$owned_phase"
        existing="$(docker ps -aq --filter "name=^/$container$")" || return
        if test -n "$existing"; then
            label="$(docker inspect --format '{{ index .Config.Labels "nerofactor.bear-practical-gate31" }}' "$existing")" || return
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
settings="$(python3 -B "$entry" preflight "${args[@]}" --authorization "$out/authorization.json" --created-output)"
mapfile -t lines <<< "$settings"
test "${#lines[@]}" -eq 6 && test "${lines[0]}" = "$out"
image=${lines[1]} acquisition=${lines[2]} jit=${lines[3]} domain=${lines[4]} initial=${lines[5]}
test "$(docker image inspect --format '{{.Id}}' "$image")" = "$image"
test "$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)" = 'NVIDIA A100 80GB PCIe'
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
for label in "$owner" nerofactor.bell-official-nero-gate29 nerofactor.bell-mask-gate25 nerofactor.bell-tensor-gate24 nerofactor.bell-practical-gate22 nerofactor.bell-geometry; do
    test -z "$(docker ps -q --filter "label=$label")"
done
printf '%s\n' "$image" >"$out/image-id.txt"

launch() {
    local phase=$1 outer=$2 inner=$3 code=0
    shift 3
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
        --mount "type=bind,src=$source,dst=/workspace,readonly" \
        --mount "type=bind,src=$out/authorization.json,dst=/authorization.json,readonly" \
        --mount "type=bind,src=$out/$phase,dst=/outputs" \
        "$@" \
        --workdir /workspace --entrypoint /usr/bin/timeout "$image" --signal=TERM --kill-after=30s "${inner}s" \
        /usr/bin/python3 -I -B "/workspace/$entry" "$phase" "${args[@]}" \
        >"$out/$phase-console.txt" 2>&1 || code=$?
    printf '%s\n' "$code" >"$out/$phase-exit-code.txt"
    cleanup_owned
    owned_phase=
    if test "$code" -ne 0; then
        tail -n 36 "$out/$phase-console.txt" >&2
        return "$code"
    fi
}

launch geometry_train 129600 129540 \
    --mount "type=bind,src=$acquisition,dst=/inputs/training,readonly" \
    --mount "type=bind,src=$jit,dst=/inputs/jit,readonly"
launch geometry_extract 14400 14340 \
    --mount "type=bind,src=$acquisition,dst=/inputs/training,readonly" \
    --mount "type=bind,src=$jit,dst=/inputs/jit,readonly" \
    --mount "type=bind,src=$domain,dst=/inputs/domain.npy,readonly" \
    --mount "type=bind,src=$out/geometry_train,dst=/inputs/G,readonly"

receiving=$out/geometry_extract/receiving
if test -f "$receiving/handoff.json"; then
    launch compatibility 3600 3540 \
        --mount "type=bind,src=$receiving,dst=/inputs/receiving,readonly"
    launch material 21600 21540 \
        --mount "type=bind,src=$receiving,dst=/inputs/receiving,readonly" \
        --mount "type=bind,src=$initial/base.json,dst=/inputs/initial/base.json,readonly" \
        --mount "type=bind,src=$initial/ambient.json,dst=/inputs/initial/ambient.json,readonly" \
        --mount "type=bind,src=$out/compatibility/public,dst=/inputs/admission,readonly"
fi
python3 -B "$entry" stage-held "${args[@]}"
if test -f "$receiving/handoff.json"; then
    launch held 14400 14340 \
        --mount "type=bind,src=$receiving,dst=/inputs/receiving,readonly" \
        --mount "type=bind,src=$out/material,dst=/inputs/A,readonly" \
        --mount "type=bind,src=$out/held-input,dst=/inputs/held,readonly" \
        --mount "type=bind,src=$out/held-manifest.json,dst=/inputs/held-manifest.json,readonly"
fi
analysis_python=/home/isavand/farima/bin/python3
code=0
timeout --foreground --signal=TERM --kill-after=30s 7200s "${analysis_python}" -B "$entry" verify "${args[@]}" \
    >"$out/verify-console.txt" 2>&1 || code=$?
printf '%s\n' "$code" >"$out/verify-exit-code.txt"
if test "$code" -ne 0; then
    tail -n 36 "$out/verify-console.txt" >&2
    exit "$code"
fi
