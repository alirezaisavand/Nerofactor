#!/usr/bin/env bash
# One diagnostic-only native Cat replay, followed by file-only verification.
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
: "${CAT_CONFIRM_SOURCE:?}" "${CAT_DIFFUSE_AUTH:?}"
test "$(id -u)" -ne 0
test "$(realpath "$CAT_CONFIRM_SOURCE")" = "$CAT_CONFIRM_SOURCE"
test "$(realpath "$CAT_DIFFUSE_AUTH")" = "$CAT_DIFFUSE_AUTH"
cd "$CAT_CONFIRM_SOURCE"
test -z "$(git status --porcelain)"
commit=$(git rev-parse HEAD)
entry=experiments/cat_diffuse_compatibility_gate18.py
freeze=docs/protocols/CAT_DIFFUSE_COMPATIBILITY_GATE18_V1.freeze.json
sha=$(sha256sum "$freeze" | cut -d' ' -f1)
auth_sha=$(sha256sum "$CAT_DIFFUSE_AUTH" | cut -d' ' -f1)
args=(--commit "$commit" --freeze-sha256 "$sha" --authorization-sha256 "$auth_sha")
spec=$(python3 -B "$entry" preflight "${args[@]}" --authorization "$CAT_DIFFUSE_AUTH")
mapfile -t settings <<< "$spec"
out=${settings[0]}
image=${settings[1]}
test "$(docker image inspect --format '{{.Id}}' "$image")" = "$image"
test "$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)" = 'NVIDIA A100 80GB PCIe'
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
for label in nerofactor.cat-confirmation-gate18 nerofactor.bell-information-gate17 nerofactor.bell-tensor-gate16 nerofactor.bell-illumination-gate15 nerofactor.bell-relight-gate14 nerofactor.bell-material-gate13 nerofactor.bell-geometry nerofactor.donut-recovery; do
    test -z "$(docker ps -q --filter "label=$label")"
done
mounts=()
for mount in "${settings[@]:2}"; do
    IFS=$'\t' read -r host native <<< "$mount"
    mounts+=(--mount "type=bind,src=$host,dst=$native,readonly")
done
test "$(df -B1 --output=avail "$(dirname "$out")" | tail -1)" -ge $((64*1024**2))
mkdir "$out"
cp "$CAT_DIFFUSE_AUTH" "$out/authorization.json"
cp "$freeze" "$out/freeze.json"
test "$(sha256sum "$out/authorization.json" | cut -d' ' -f1)" = "$auth_sha"
test "$(sha256sum "$out/freeze.json" | cut -d' ' -f1)" = "$sha"
printf '%s\n' "$image" >"$out/image-id.txt"
name="$(basename "$out")"
cleanup_owned() {
    local id label
    id=$(docker ps -aq --filter "name=^/$name$")
    if test -n "$id"; then
        label=$(docker inspect --format '{{ index .Config.Labels "nerofactor.cat-confirmation-gate18" }}' "$id")
        test "$label" = "$name"
        docker rm --force "$id" >>"$out/cleanup.txt" 2>&1
    fi
    test -z "$(docker ps -aq --filter "name=^/$name$")"
    printf 'absent\n' >"$out/container-absent.txt"
}
trap cleanup_owned EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
code=0
printf 'Cat diffuse diagnostic console is at %s/console.txt\n' "$out"
timeout --foreground --signal=TERM --kill-after=30s 480s \
    docker run --rm --pull=never --init --cidfile "$out/container.cid" \
    --name "$name" --label "nerofactor.cat-confirmation-gate18=$name" \
    --user "$(id -u):$(id -g)" --gpus device=0 --network none --read-only --cap-drop ALL \
    --security-opt no-new-privileges:true --memory 64g --memory-swap 64g --cpus 4 --pids-limit 128 \
    --shm-size 2g --ulimit core=0 --tmpfs /tmp:rw,nosuid,nodev,noexec,size=256m \
    --env HOME=/tmp --env XDG_CACHE_HOME=/tmp --env OMP_NUM_THREADS=4 --env OPENBLAS_NUM_THREADS=4 \
    --env MKL_NUM_THREADS=4 --mount "type=bind,src=$CAT_CONFIRM_SOURCE,dst=/workspace,readonly" \
    --mount "type=bind,src=$out/authorization.json,dst=/authorization.json,readonly" \
    --mount "type=bind,src=$out,dst=/outputs" "${mounts[@]}" \
    --workdir /workspace --entrypoint /usr/bin/timeout "$image" \
    --signal=TERM --kill-after=20s 420s /usr/bin/python3 -I -B "/workspace/$entry" \
    native "${args[@]}" >"$out/console.txt" 2>&1 || code=$?
printf '%s\n' "$code" >"$out/exit-code.txt"
cleanup_owned
trap - EXIT
if test "$code" -ne 0; then tail -60 "$out/console.txt" >&2; exit "$code"; fi
timeout --foreground --signal=TERM --kill-after=20s 60s python3 -B "$entry" verify "${args[@]}"
