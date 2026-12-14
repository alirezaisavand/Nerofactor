#!/usr/bin/env bash
# Two serial 50k Bear G histories with a temporary normal prior in the established persistent lifecycle.
set -euo pipefail
entry=experiments/bear_normal_gate37.py
freeze=docs/protocols/BEAR_NORMAL_GUIDANCE_GATE37_V4.freeze.json
if [[ $# -eq 0 ]]; then
    : "${BEAR_GATE37_GEOMETRY_AUTH:?}"
    source="$(cd "$(dirname "$0")/.." && pwd -P)"
    cd "$source"
    test "$(id -u)" -ne 0
    commit="$(git rev-parse HEAD)"
    sha="$(sha256sum "$freeze" | cut -d' ' -f1)"
    auth="$(realpath "$BEAR_GATE37_GEOMETRY_AUTH")"
    auth_sha="$(sha256sum "$auth" | cut -d' ' -f1)"
    server="$(tmux display-message -p '#{pid}')"
    read -r ppid tty < <(ps -o ppid=,tty= -p "$server")
    test "$ppid" = 1 && test "$tty" = '?'
    test "$(cat "/proc/$server/cgroup")" != "$(cat "/proc/$$/cgroup")"
    settings="$(/home/isavand/farima/bin/python3 -B "$entry" preflight --commit "$commit" --freeze-sha256 "$sha" \
        --authorization-sha256 "$auth_sha" --authorization "$auth")"
    mapfile -t lines <<< "$settings"
    test "${#lines[@]}" -eq 12
    out=${lines[0]}
    mkdir "$out"
    cp "$freeze" "$out/freeze.json"
    cp "$auth" "$out/authorization.json"
    test "$(sha256sum "$out/authorization.json" | cut -d' ' -f1)" = "$auth_sha"
    tmux new-session -d -s "$(basename "$out")" \
        timeout --foreground --signal=TERM --kill-after=30s "${lines[5]}s" bash "$source/experiments/run_bear_normal_gate37.sh" \
        --bounded "$source" "$out" "$server" "$commit" "$sha" "$auth_sha" "${lines[@]:1:4}" "${lines[@]:6}"
    printf 'Gate 37 geometry host log %s\n' "$out/host-console.txt"
    exit
fi

test "$#" -eq 17 && test "$1" = --bounded
source=$2 out=$3 server=$4 commit=$5 sha=$6 auth_sha=$7
shift 7
image=$1 acquisition=$2 jit=$3 domain=$4 train_outer=$5 train_inner=$6 extract_outer=$7 extract_inner=$8 verify_seconds=$9 targets=${10}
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
test "$(docker image inspect --format '{{.Id}}' "$image")" = "$image"
test "$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)" = 'NVIDIA A100 80GB PCIe'
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
for label in "$owner" nerofactor.bear-initialization-gate32 nerofactor.bell-official-nero-gate29 nerofactor.bell-mask-gate25 nerofactor.bell-tensor-gate24 nerofactor.bell-practical-gate22 nerofactor.bell-geometry; do
    test -z "$(docker ps -q --filter "label=$label")"
done
printf '%s\n' "$image" >"$out/image-id.txt"

/home/isavand/farima/bin/python3 -B "$entry" stage "${args[@]}"

launch() {
    local phase=$1 outer=$2 inner=$3 code=0
    shift 3
    test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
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
        --mount "type=bind,src=$out/runtime-source,dst=/workspace,readonly" \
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

for arm in original guided; do
    normal_input=()
    if [[ "$arm" == guided ]]; then
        normal_input=(--mount "type=bind,src=$targets,dst=/inputs/normal-targets,readonly")
    fi
    launch "$arm-train" "$train_outer" "$train_inner" \
        --mount "type=bind,src=$acquisition,dst=/inputs/training,readonly" \
        --mount "type=bind,src=$jit,dst=/inputs/jit,readonly" \
        --mount "type=bind,src=$out/prefix-input,dst=/inputs/prefix,readonly" "${normal_input[@]}"
    launch "$arm-extract" "$extract_outer" "$extract_inner" \
        --mount "type=bind,src=$jit,dst=/inputs/jit,readonly" \
        --mount "type=bind,src=$domain,dst=/inputs/domain.npy,readonly" \
        --mount "type=bind,src=$out/$arm-train,dst=/inputs/G,readonly"
done

code=0
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    timeout --foreground --signal=TERM --kill-after=30s "${verify_seconds}s" /home/isavand/farima/bin/python3 -B "$entry" verify "${args[@]}" \
    >"$out/verify-console.txt" 2>&1 || code=$?
printf '%s\n' "$code" >"$out/verify-exit-code.txt"
if test "$code" -ne 0; then
    tail -n 36 "$out/verify-console.txt" >&2
    exit "$code"
fi
