#!/usr/bin/env bash
# Reuse the Gate 29 detached host lifecycle for both Sphere arms.
set -euo pipefail
entry=experiments/run_smoothcylinder_consensus.py
freeze=docs/protocols/SMOOTHCYLINDER_CONSENSUS_SCREEN_V1.freeze.json
settings_error() {
    printf 'Sphere baseline %s settings: %s
' "$1" "$2" >&2
    return 1
}

parse_settings() {
    local phase=$1 payload=$2 expected_out=${3-}
    local -a lines
    if [[ -z $payload ]]; then
        settings_error "$phase" 'expected six nonempty lines, received no output'
        return 1
    fi
    mapfile -t lines <<< "$payload"
    if [[ ${#lines[@]} -ne 6 ]]; then
        settings_error "$phase" "expected six lines, received ${#lines[@]}"
        return 1
    fi
    if [[ ${lines[0]} != /* || ${lines[0]} =~ [[:cntrl:]] ||
          ( -n $expected_out && ${lines[0]} != "$expected_out" ) ||
          ! ${lines[1]} =~ ^sha256:[a-f0-9]{64}$ ]]; then
        settings_error "$phase" 'invalid output directory or runtime image digest'
        return 1
    fi
    local index
    for index in 2 3 4 5; do
        if [[ ${lines[index]} != /* || ${lines[index]} =~ [[:cntrl:]] ||
              ${lines[index]} == *,* ]]; then
            settings_error "$phase" "invalid absolute mount path on line $((index+1))"
            return 1
        fi
    done
    out=${lines[0]} image=${lines[1]} rgb_i=${lines[2]} rgb_a=${lines[3]}
    mask=${lines[4]} jit=${lines[5]}
}

if [[ $# -eq 0 ]]; then
    : "${SMOOTHCYLINDER_CONSENSUS_AUTH:?}"
    source="$(cd "$(dirname "$0")/.." && pwd -P)"
    cd "$source"
    test "$(id -u)" -ne 0
    commit="$(git rev-parse HEAD)"
    sha="$(sha256sum "$freeze" | cut -d' ' -f1)"
    auth="$(realpath "$SMOOTHCYLINDER_CONSENSUS_AUTH")"
    auth_sha="$(sha256sum "$auth" | cut -d' ' -f1)"
    server="$(tmux display-message -p '#{pid}')"
    read -r ppid tty < <(ps -o ppid=,tty= -p "$server")
    test "$ppid" = 1 && test "$tty" = '?'
    test "$(cat "/proc/$server/cgroup")" != "$(cat "/proc/$$/cgroup")"
    settings="$(/home/isavand/farima/bin/python3 -B "$entry" preflight --commit "$commit" --freeze-sha256 "$sha" \
        --authorization-sha256 "$auth_sha" --authorization "$auth")"
    parse_settings preflight "$settings"
    mkdir "$out"
    cp "$freeze" "$out/freeze.json"
    cp "$auth" "$out/authorization.json"
    test "$(sha256sum "$out/authorization.json" | cut -d' ' -f1)" = "$auth_sha"
    tmux new-session -d -s "$(basename "$out")" \
        timeout --foreground --signal=TERM --kill-after=30s 32400s bash "$source/experiments/run_smoothcylinder_consensus.sh" \
        --bounded "$source" "$out" "$server" "$commit" "$sha" "$auth_sha"
    printf 'Sphere baseline host log %s\n' "$out/host-console.txt"
    exit
fi

if [[ $# -ne 7 || $1 != --bounded ]]; then
    printf 'Sphere baseline launcher: invalid bounded invocation\n' >&2
    exit 2
fi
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
owner=nerofactor.sphere-scalar-nero
owned_phase=
cleanup_owned() {
    if test -n "$owned_phase"; then
        local container existing label
        container="$name-${owned_phase//\//-}"
        existing="$(docker ps -aq --filter "name=^/$container$")" || return
        if test -n "$existing"; then
            label="$(docker inspect --format '{{ index .Config.Labels "nerofactor.sphere-scalar-nero" }}' "$existing")" || return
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
settings="$(/home/isavand/farima/bin/python3 -B "$entry" stage "${args[@]}")"
parse_settings stage "$settings" "$out"
test "$(docker image inspect --format '{{.Id}}' "$image")" = "$image"
test "$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)" = 'NVIDIA A100 80GB PCIe'
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
for label in "$owner" nerofactor.bell-official-nero-gate29 nerofactor.bell-mask-gate25 nerofactor.bell-tensor-gate24 nerofactor.bell-practical-gate22 nerofactor.bell-geometry; do
    test -z "$(docker ps -q --filter "label=$label")"
done
printf '%s\n' "$image" >"$out/image-id.txt"

launch() {
    local arm=$1 mode=$2 outer=$3 inner=$4 source_code=$5 mountpoint=$6 code=0
    shift 6
    local phase="$arm/$mode"
    mkdir -p "$out/$phase"
    owned_phase=$phase
    timeout --foreground --signal=TERM --kill-after=30s "${outer}s" \
        docker run --rm --pull=never --init --cidfile "$out/$phase-container.cid" \
        --name "$name-${phase//\//-}" --label "$owner=$name" \
        --user "$(id -u):$(id -g)" --gpus device=0 --network none --read-only --cap-drop ALL \
        --security-opt no-new-privileges:true --memory 128g --memory-swap 128g --cpus 4 --pids-limit 256 \
        --shm-size 4g --ulimit core=0 --tmpfs /tmp:rw,nosuid,nodev,noexec,size=512m \
        --env MAX_JOBS=4 --env TORCH_CUDA_ARCH_LIST=8.0 --env TORCH_EXTENSIONS_DIR=/outputs/torch_extensions \
        --env HOME=/tmp --env XDG_CACHE_HOME=/tmp --env OMP_NUM_THREADS=4 --env MKL_NUM_THREADS=4 \
        --env OPENBLAS_NUM_THREADS=4 --env PYTHONDONTWRITEBYTECODE=1 \
        --mount "type=bind,src=$source_code,dst=$mountpoint,readonly" \
        --mount "type=bind,src=$out/official,dst=/inputs/official,readonly" \
        --mount "type=bind,src=$out/authorization.json,dst=/authorization.json,readonly" \
        --mount "type=bind,src=$out/$phase,dst=/outputs" \
        --mount "type=bind,src=$jit,dst=/inputs/jit,readonly" \
        --mount "type=bind,src=$out/moments,dst=/inputs/moments,readonly" "$@" \
        --workdir "$mountpoint" --entrypoint /usr/bin/timeout "$image" --signal=TERM --kill-after=30s "${inner}s" \
        /usr/bin/python3 -I -B "$mountpoint/$entry" "$mode" --arm "$arm" "${args[@]}" \
        >"$out/$phase-console.txt" 2>&1 || code=$?
    printf '%s\n' "$code" >"$out/$phase-exit-code.txt"
    cleanup_owned
    owned_phase=
    if test "$code" -ne 0; then
        tail -n 36 "$out/$phase-console.txt" >&2
        return "$code"
    fi
}

launch T-A train 21600 21540 "$out/worker" /worker \
    --mount "type=bind,src=$rgb_i,dst=/inputs/training,readonly" \
    --mount "type=bind,src=$out/orientation,dst=/inputs/orientation,readonly"
# Verify paired initialization and streams before opening endpoint windows.
cpu_phase() {
    local phase=$1 seconds=$2 code=0
    (
        ulimit -v 67108864
        timeout --foreground --signal=TERM --kill-after=30s "${seconds}s" \
            env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            taskset -c 0-3 /home/isavand/farima/bin/python3 -B "$entry" "$phase" "${args[@]}"
    ) >"$out/$phase-console.txt" 2>&1 || code=$?
    printf '%s\n' "$code" >"$out/$phase-exit-code.txt"
    if test "$code" -ne 0; then
        tail -n 36 "$out/$phase-console.txt" >&2
        return "$code"
    fi
}

cpu_phase pair 600
for arm in T-A; do
    launch "$arm" evaluate 3600 3540 "$source" /workspace \
        --mount "type=bind,src=$out/$arm/train,dst=/inputs/training-result,readonly" \
        --mount "type=bind,src=$mask,dst=/inputs/mask.npy,readonly"
done
cpu_phase verify 3600
