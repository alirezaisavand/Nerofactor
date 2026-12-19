#!/usr/bin/env bash
set -euo pipefail
: "${SPHERE_STAGE2_HELD_AUTH:?}"
source_path=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$source_path"
test -z "$(git status --porcelain)"
commit=$(git rev-parse HEAD)
freeze=docs/protocols/SPHERE_STAGE2_HELD_HDR_CONTINUATION_V1.freeze.json
sha=$(sha256sum "$freeze" | cut -d' ' -f1)
auth=$(realpath "$SPHERE_STAGE2_HELD_AUTH")
auth_sha=$(sha256sum "$auth" | cut -d' ' -f1)
server=$(tmux display-message -p '#{pid}')
read -r ppid tty < <(ps -o ppid=,tty= -p "$server")
test "$ppid" = 1 && test "$tty" = '?'
entry=experiments/sphere_stage2_held_continuation.py
args=(--commit "$commit" --freeze-sha256 "$sha" --authorization-sha256 "$auth_sha")
out=$(/home/isavand/farima/bin/python3 -B "$entry" preflight "${args[@]}" --authorization "$auth")
test "$out" = /home/isavand/paper/evidence/sphere-stage2-held-hdr-continuation-v1-3d50f8e73df9474cb679c63e836f4a9b
image=sha256:40024bfedce45251e359d6af63f26bf5a497136d2916d8b06046cc09b5f45331
test "$(docker image inspect --format '{{.Id}}' "$image")" = "$image"
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
test "$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)" = 'NVIDIA A100 80GB PCIe'
test -z "$(docker ps -q --filter label=nerofactor.sphere-stage2-held)"
test "$(df -B1 --output=avail "$(dirname "$out")" | tail -1)" -ge $((3*1024**3))
mkdir "$out"
cp "$auth" "$out/authorization.json"
cp "$freeze" "$out/freeze.json"
printf '%s\n' "$image" > "$out/image-id.txt"
printf '%s\n' "$server" > "$out/tmux-server.pid"
# Bind the exact command in a fresh output-local shell script. The persistent
# server owns native execution, container removal, CPU verification and exit.
command_file="$out/host.sh"
{
    printf 'source_path=%q\nout=%q\nimage=%q\ncommit=%q\nsha=%q\nauth_sha=%q\n' "$source_path" "$out" "$image" "$commit" "$sha" "$auth_sha"
    cat <<'BODY'
set -euo pipefail
cd "$source_path"
exec >> "$out/host-console.txt" 2>&1
name=$(basename "$out")
cleanup() {
    local id
    id=$(docker ps -aq --filter "name=^/$name$")
    if test -n "$id"; then
        test "$(docker inspect --format '{{ index .Config.Labels "nerofactor.sphere-stage2-held" }}' "$id")" = "$name" || return 125
        docker rm --force "$id" || return 125
    fi
    test -z "$(docker ps -aq --filter "name=^/$name$")" || return 125
    printf 'absent\n' > "$out/container-absent.txt"
    return 0
}
finalize() { local code=$?; cleanup || code=125; printf '%s\n' "$code" > "$out/host-exit-code.txt"; exit "$code"; }
trap finalize EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
test "$(git rev-parse HEAD)" = "$commit" && test -z "$(git status --porcelain)"
test "$(sha256sum "$out/freeze.json" | cut -d' ' -f1)" = "$sha"
test "$(sha256sum "$out/authorization.json" | cut -d' ' -f1)" = "$auth_sha"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
parent=/home/isavand/paper/evidence/sphere-stage2-ambient-joint-pair-v1-619bd5b90bdb4df89fdfebd19a0bf441
ref=/home/isavand/paper/evidence/sphere-stage2-linear-reference-v1-46002e1a3c5c4866bbb0cd085853523f
analysis="$ref-analysis-v1"
oracle=/home/isavand/paper/evidence/sphere-scene-phase1-b4ce23b96a7a4072a7d1a0658ddd7d23/reference.npz
entry=experiments/sphere_stage2_held_continuation.py
args=(--commit "$commit" --freeze-sha256 "$sha" --authorization-sha256 "$auth_sha")
code=0
timeout --foreground --signal=TERM --kill-after=30s 28800s \
 docker run --rm --pull=never --init --name "$name" --label "nerofactor.sphere-stage2-held=$name" --cidfile "$out/container.cid" \
 --user "$(id -u):$(id -g)" --gpus device=0 --network none --read-only --cap-drop ALL --security-opt no-new-privileges:true \
 --memory 64g --memory-swap 64g --cpus 4 --pids-limit 128 --shm-size 2g --ulimit core=0 --tmpfs /tmp:rw,nosuid,nodev,noexec,size=256m \
 --env HOME=/tmp --env XDG_CACHE_HOME=/tmp --env OMP_NUM_THREADS=4 --env OPENBLAS_NUM_THREADS=4 --env MKL_NUM_THREADS=4 \
 --mount "type=bind,src=$source_path,dst=/workspace,readonly" --mount "type=bind,src=$out/authorization.json,dst=/authorization.json,readonly" \
 --mount "type=bind,src=$out,dst=/outputs" --mount "type=bind,src=$parent,dst=/inputs/parent,readonly" \
 --mount "type=bind,src=$analysis/hdr.npy,dst=/inputs/hdr,readonly" --mount "type=bind,src=$oracle,dst=/inputs/oracle,readonly" \
 --mount "type=bind,src=$analysis/optimization-inputs/N-A,dst=/inputs/N-A/data,readonly" --mount "type=bind,src=$ref/receivers/N-A/held,dst=/inputs/N-A/held,readonly" \
 --mount "type=bind,src=$analysis/optimization-inputs/T-A,dst=/inputs/T-A/data,readonly" --mount "type=bind,src=$ref/receivers/T-A/held,dst=/inputs/T-A/held,readonly" \
 --workdir /workspace --entrypoint /usr/bin/timeout "$image" --signal=TERM --kill-after=20s 28740s \
 /usr/bin/python3 -I -B "/workspace/$entry" native "${args[@]}" --authorization /authorization.json > "$out/native-console.txt" 2>&1 || code=$?
printf '%s\n' "$code" > "$out/native-exit-code.txt"
cleanup
if test "$code" != 0; then tail -60 "$out/native-console.txt" >&2; exit "$code"; fi
MPLCONFIGDIR=/tmp CUDA_VISIBLE_DEVICES='' timeout --foreground --signal=TERM --kill-after=30s 1800s taskset -c 0-3 /home/isavand/farima/bin/python3 -B "$entry" verify "${args[@]}" --authorization "$out/authorization.json"
BODY
} > "$command_file"
tmux new-session -d -s "$(basename "$out")" bash "$command_file"
printf 'Sphere held continuation log %s\n' "$out/host-console.txt"
