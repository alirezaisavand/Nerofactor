#!/usr/bin/env bash
# Start only in an independently hosted tmux server. The batch owns every phase.
set -euo pipefail
if [[ $# -eq 0 ]]; then
    : "${BELL_MASK_FACTORIAL_AUTH:?}"
    source="$(cd "$(dirname "$0")/.." && pwd -P)"
    cd "$source"
    test "$(id -u)" -ne 0
    commit="$(git rev-parse HEAD)"
    freeze=docs/protocols/BELL_MASK_TENSOR_GATE25_V1.freeze.json
    sha="$(sha256sum "$freeze" | cut -d' ' -f1)"
    auth="$(realpath "$BELL_MASK_FACTORIAL_AUTH")"
    auth_sha="$(sha256sum "$auth" | cut -d' ' -f1)"
    test "$auth_sha" != ""
    server="$(tmux display-message -p '#{pid}')"
    read -r _ ppid tty < <(ps -o pid=,ppid=,tty= -p "$server")
    test "$ppid" = 1 && test "$tty" = '?'
    test "$(cat "/proc/$server/cgroup")" != "$(cat "/proc/$$/cgroup")"
    entry=experiments/bell_geometry_gate25.py
    settings="$(python3 -B "$entry" preflight --commit "$commit" --freeze-sha256 "$sha" \
        --authorization-sha256 "$auth_sha" --authorization "$auth")"
    mapfile -t lines <<< "$settings"
    test "${#lines[@]}" -eq 1
    batch=${lines[0]}
    mkdir "$batch"
    cp "$freeze" "$batch/freeze.json"
    cp "$auth" "$batch/authorization.json"
    test "$(sha256sum "$batch/authorization.json" | cut -d' ' -f1)" = "$auth_sha"
    tmux new-session -d -s "$(basename "$batch")" \
        timeout --foreground --signal=TERM --kill-after=30s 288000s bash "$source/experiments/run_bell_mask_tensor_gate25.sh" --bounded \
        "$source" "$batch" "$server"
    printf 'Gate 25 host log %s\n' "$batch/host-console.txt"
    exit
fi

test "$#" -eq 4 && test "$1" = --bounded
source=$2 batch=$3 launcher_server=$4
cd "$source"
exec >>"$batch/host-console.txt" 2>&1
commit="$(git rev-parse HEAD)"
sha="$(sha256sum "$batch/freeze.json" | cut -d' ' -f1)"
auth_sha="$(sha256sum "$batch/authorization.json" | cut -d' ' -f1)"
entry=experiments/bell_geometry_gate25.py
test "${TMUX##*,}" != "${TMUX-}"
tmux_session=${TMUX#*,}
test "${tmux_session%%,*}" = "$launcher_server"
printf '%s\n' "$launcher_server" >"$batch/tmux-server.pid"
args=(--commit "$commit" --freeze-sha256 "$sha" --authorization-sha256 "$auth_sha")
record_exit() {
    printf '%s\n' "$1" >"$batch/host-exit-code.txt"
}
trap 'record_exit "$?"' EXIT
settings="$(python3 -B "$entry" stage "${args[@]}")"
mapfile -t lines <<< "$settings"
test "${#lines[@]}" -eq 5 && test "${lines[0]}" = "$batch"
image=${lines[1]} oracle=${lines[2]} mask=${lines[3]} jit=${lines[4]}
test "$(docker image inspect --format '{{.Id}}' "$image")" = "$image"
test "$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)" = 'NVIDIA A100 80GB PCIe'
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
for owner in nerofactor.bell-mask-gate25 nerofactor.bell-tensor-gate24 nerofactor.bell-practical-gate22 nerofactor.bell-background-opacity nerofactor.bell-geometry-evolution nerofactor.bell-geometry nerofactor.bell-heterogeneous nerofactor.donut-recovery nerofactor.donut-geometry; do
    test -z "$(docker ps -q --filter "label=$owner")"
done
owned_phase=
cleanup_owned() {
    if test -n "$owned_phase"; then
        local owned_name label existing
        owned_name="$name-$owned_phase"
        existing=$(docker ps -aq --filter "name=^/$owned_name$") || return
        if test -n "$existing"; then
            label=$(docker inspect --format '{{ index .Config.Labels "nerofactor.bell-mask-gate25" }}' "$existing") || return
            test "$label" = "$name" || return
            docker rm --force "$existing" >>"$out/cleanup.txt" 2>&1 || return
        fi
        existing=$(docker ps -aq --filter "name=^/$owned_name$") || return
        test -z "$existing" || return
        printf 'absent\n' >"$out/$owned_phase-container-absent.txt"
    fi
}
trap 'code=$?; cleanup_owned || code=1; record_exit "$code"; exit "$code"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

launch() {
    local phase=$1 outer=$2 inner=$3 code
    shift 3
    mkdir "$out/$phase"
    owned_phase=$phase
    printf 'Gate 25 %s %s console is at %s/%s-console.txt\n' "$arm" "$phase" "$out" "$phase"
    code=0
    timeout --foreground --signal=TERM --kill-after=30s "${outer}s" \
        docker run --rm --pull=never --init --cidfile "$out/$phase-container.cid" \
        --name "$name-$phase" --label "nerofactor.bell-mask-gate25=$name" \
        --user "$(id -u):$(id -g)" --gpus device=0 --network none --read-only --cap-drop ALL \
        --security-opt no-new-privileges:true --memory 128g --memory-swap 128g --cpus 4 --pids-limit 256 \
        --shm-size 4g --ulimit core=0 --tmpfs /tmp:rw,nosuid,nodev,noexec,size=512m \
        --env MAX_JOBS=4 --env TORCH_EXTENSIONS_DIR=/outputs/torch_extensions \
        --env HOME=/tmp --env XDG_CACHE_HOME=/tmp --env OMP_NUM_THREADS=4 --env MKL_NUM_THREADS=4 \
        --env OPENBLAS_NUM_THREADS=4 --mount "type=bind,src=$source,dst=/workspace,readonly" \
        --mount "type=bind,src=$batch/authorization.json,dst=/authorization.json,readonly" \
        --mount "type=bind,src=$out/$phase,dst=/outputs" "$@" \
        --mount "type=bind,src=$jit,dst=/inputs/jit,readonly" \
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

file_phase() {
    local dest=$1 phase=$2 code=0
    shift 2
    timeout --foreground --kill-after=30s 3600s python3 -B "$entry" "$phase" "$@" \
        >"$dest/$phase-console.txt" 2>&1 || code=$?
    printf '%s\n' "$code" >"$dest/$phase-exit-code.txt"
    if test "$code" -ne 0; then
        tail -n 36 "$dest/$phase-console.txt" >&2
        return "$code"
    fi
}

for arm in 25-A 25-B; do
    out=$batch/$arm
    name="$(basename "$batch")-$arm"
    args=(--commit "$commit" --freeze-sha256 "$sha" --authorization-sha256 "$auth_sha" --arm "$arm")
    mkdir "$out"
    printf '%s\n' "$image" >"$out/image-id.txt"
    launch train 129600 129540 --mount "type=bind,src=$batch/training-rgb,dst=/inputs/training,readonly"
done
for arm in 25-A 25-B; do
    out=$batch/$arm
    name="$(basename "$batch")-$arm"
    args=(--commit "$commit" --freeze-sha256 "$sha" --authorization-sha256 "$auth_sha" --arm "$arm")
    launch evaluate 7200 7140 \
        --mount "type=bind,src=$out/train,dst=/inputs/training-result,readonly" \
        --mount "type=bind,src=$oracle,dst=/inputs/oracle,readonly" \
        --mount "type=bind,src=$mask,dst=/inputs/mask.npy,readonly"
    file_phase "$out" verify "${args[@]}"
done
file_phase "$batch" report \
    --commit "$commit" --freeze-sha256 "$sha" --authorization-sha256 "$auth_sha"
