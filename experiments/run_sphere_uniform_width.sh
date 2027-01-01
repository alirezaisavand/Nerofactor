#!/usr/bin/env bash
set -euo pipefail
: "${SPHERE_UNIFORM_WIDTH_AUTH:?}"
source_path=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$source_path"
test -z "$(git status --porcelain)"
commit=$(git rev-parse HEAD)
freeze=docs/protocols/SPHERE_UNIFORM_WIDTH_V1.freeze.json
sha=$(sha256sum "$freeze" | cut -d' ' -f1)
auth=$(realpath "$SPHERE_UNIFORM_WIDTH_AUTH")
auth_sha=$(sha256sum "$auth" | cut -d' ' -f1)
server=$(tmux display-message -p '#{pid}')
read -r ppid tty < <(ps -o ppid=,tty= -p "$server")
test "$ppid" = 1 && test "$tty" = '?'
python=/home/isavand/farima/bin/python3
entry=experiments/sphere_uniform_width.py
args=(--commit "$commit" --freeze-sha256 "$sha" --authorization-sha256 "$auth_sha")
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
out=$("$python" -B "$entry" preflight "${args[@]}" --authorization "$auth")
mapfile -t settings < <("$python" -B -c '
import json,sys
f=json.load(open(sys.argv[1])); a=f["panel"]["archive"]
for v in (f["image"],f["geometry_path"],a["hdr"]["path"],a["held_root"],f["resources"]["whole_seconds"]): print(v)
' "$freeze")
test "${#settings[@]}" -eq 5
image=${settings[0]} geometry=${settings[1]} hdr=${settings[2]} archive=${settings[3]} whole=${settings[4]}
test "$(docker image inspect --format '{{.Id}}' "$image")" = "$image"
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
test "$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)" = 'NVIDIA A100 80GB PCIe'
test "$(df -B1 --output=avail "$(dirname "$out")" | tail -1)" -ge $((2*1024**3))
mkdir "$out"
cp "$auth" "$out/authorization.json"
cp "$freeze" "$out/freeze.json"
printf '%s\n' "$server" > "$out/tmux-server.pid"
printf '%s\n' "$image" > "$out/image-id.txt"

# tmux owns the whole ordered batch, including verification and cleanup.
{
    printf 'source_path=%q\nout=%q\nimage=%q\ncommit=%q\nsha=%q\nauth_sha=%q\ngeometry=%q\nhdr=%q\narchive=%q\npython=%q\nentry=%q\n' \
        "$source_path" "$out" "$image" "$commit" "$sha" "$auth_sha" "$geometry" "$hdr" "$archive" "$python" "$entry"
    cat <<'BATCH'
set -euo pipefail
cd "$source_path"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
exec >> "$out/host-console.txt" 2>&1
args=(--commit "$commit" --freeze-sha256 "$sha" --authorization-sha256 "$auth_sha")
test "$(git rev-parse HEAD)" = "$commit"
test -z "$(git status --porcelain)"
test "$(sha256sum "$out/freeze.json" | cut -d' ' -f1)" = "$sha"
test "$(sha256sum "$out/authorization.json" | cut -d' ' -f1)" = "$auth_sha"
name= step=
cleanup() {
    if test -z "$name"; then return 0; fi
    local id
    id=$(docker ps -aq --filter "name=^/$name$")
    if test -n "$id"; then
        test "$(docker inspect --format '{{ index .Config.Labels "nerofactor.sphere-uniform-width" }}' "$id")" = "$name" || return 125
        docker rm --force "$id" || return 125
    fi
    test -z "$(docker ps -aq --filter "name=^/$name$")" || return 125
    printf 'absent\n' > "$out/$step-container-absent.txt"
}
finalize() { local code=$?; cleanup || code=125; printf '%s\n' "$code" > "$out/host-exit-code.txt"; exit "$code"; }
trap finalize EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
run_native() {
    step=$1
    local phase=$2 seconds=$3 code=0
    shift 3
    name="$(basename "$out")-$step"
    mkdir "$out/$step"
    timeout --foreground --signal=TERM --kill-after=30s "${seconds}s" \
      docker run --rm --pull=never --init --name "$name" --label "nerofactor.sphere-uniform-width=$name" \
        --cidfile "$out/$step.cid" --user "$(id -u):$(id -g)" --gpus device=0 --network none --read-only \
        --cap-drop ALL --security-opt no-new-privileges:true --memory 64g --memory-swap 64g --cpus 4 --pids-limit 128 \
        --shm-size 2g --ulimit core=0 --tmpfs /tmp:rw,nosuid,nodev,noexec,size=256m \
        --env HOME=/tmp --env XDG_CACHE_HOME=/tmp --env OMP_NUM_THREADS=4 --env OPENBLAS_NUM_THREADS=4 --env MKL_NUM_THREADS=4 \
        --mount "type=bind,src=$source_path,dst=/workspace,readonly" \
        --mount "type=bind,src=$out/authorization.json,dst=/authorization.json,readonly" \
        --mount "type=bind,src=$out/$step,dst=/outputs" "${mounts[@]}" \
        --workdir /workspace --entrypoint /usr/bin/timeout "$image" --signal=TERM --kill-after=20s "$((seconds-60))s" \
        /usr/bin/python3 -I -B "/workspace/$entry" "$phase" "${args[@]}" --authorization /authorization.json "$@" > "$out/$step-console.txt" 2>&1 || code=$?
    printf '%s\n' "$code" > "$out/$step-exit-code.txt"
    cleanup
    name=
    if test "$code" -ne 0; then tail -40 "$out/$step-console.txt" >&2; return "$code"; fi
    test "$(du -sb "$out" | cut -f1)" -le $((2*1024**3))
}
verify() {
    local phase=$1 max=$2 code=0
    shift 2
    CUDA_VISIBLE_DEVICES='' MPLCONFIGDIR=/tmp timeout --foreground --kill-after=30s "${max}s" \
        taskset -c 0-3 "$python" -B "$entry" "$phase" "${args[@]}" --authorization "$out/authorization.json" "$@" || code=$?
    printf '%s\n' "$code" > "$out/$step-$phase-exit-code.txt"
    return "$code"
}
common_mounts=(--mount "type=bind,src=$hdr,dst=/inputs/hdr.npy,readonly"
               --mount "type=bind,src=$geometry,dst=/inputs/geometry.npz,readonly")
step=admission
verify stage 1200

mounts=("${common_mounts[@]}" --mount "type=bind,src=$out/fit.npz,dst=/inputs/fit.npz,readonly")
run_native train train 4800
verify verify-train 600
mounts=("${common_mounts[@]}" --mount "type=bind,src=$archive,dst=/inputs/archive,readonly"
        --mount "type=bind,src=$out/endpoints/D9.json,dst=/inputs/D9.json,readonly"
        --mount "type=bind,src=$out/endpoints/Physical.json,dst=/inputs/Physical.json,readonly")
run_native held held 3600
verify report 1200
test "$(du -sb "$out" | cut -f1)" -le $((2*1024**3))
BATCH
} > "$out/host.sh"
tmux new-window -d -n sphere-uniform-width \
    "timeout --foreground --signal=TERM --kill-after=30s ${whole}s bash $(printf '%q' "$out/host.sh")"
printf 'Sphere uniform-width run log %s\n' "$out/host-console.txt"
