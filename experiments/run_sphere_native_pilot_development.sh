#!/usr/bin/env bash
# Bounded V2 profiling and verification only.
set -euo pipefail
mode=$1
out=$2
entry=experiments/sphere_native_pilot_development.py
settings="$(/home/isavand/farima/bin/python3 -B "$entry" "$mode" "$out")"
mapfile -t values <<< "$settings"
test "${#values[@]}" -eq 5
image=${values[0]} jit=${values[1]} reference=${values[2]} seconds=${values[3]} sha=${values[4]}
[[ $seconds =~ ^(300|1200)$ && $sha =~ ^[0-9a-f]{64}$ ]]
test "$(docker image inspect --format '{{.Id}}' "$image")" = "$image"
test "$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)" = 'NVIDIA A100 80GB PCIe'
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
mkdir "$out/native"
name="$(basename "$out")"
status=0
timeout --foreground --signal=TERM --kill-after=30s "${seconds}s" \
    docker run --rm --pull=never --init --cidfile "$out/container.cid" --name "$name" \
    --label "nerofactor.sphere-v2-development=$name" --user "$(id -u):$(id -g)" \
    --gpus device=0 --network none --read-only --cap-drop ALL --security-opt no-new-privileges:true \
    --memory 48g --memory-swap 48g --cpus 4 --pids-limit 256 --shm-size 4g \
    --tmpfs /tmp:rw,nosuid,nodev,size=512m --env HOME=/tmp --env MAX_JOBS=4 \
    --env OMP_NUM_THREADS=4 --env OPENBLAS_NUM_THREADS=4 --env TORCH_CUDA_ARCH_LIST=8.0 \
    --env TORCH_EXTENSIONS_DIR=/outputs/torch_extensions \
    --mount "type=bind,src=$out/source,dst=/workspace,readonly" \
    --mount "type=bind,src=$out/official,dst=/inputs/official,readonly" \
    --mount "type=bind,src=$out/moments,dst=/inputs/moments,readonly" \
    --mount "type=bind,src=$out/freeze.json,dst=/freeze.json,readonly" \
    --mount "type=bind,src=$out/authorization.json,dst=/authorization.json,readonly" \
    --mount "type=bind,src=$out/native,dst=/outputs" \
    --mount "type=bind,src=$jit,dst=/inputs/jit,readonly" \
    --mount "type=bind,src=$reference,dst=/inputs/probe-reference,readonly" \
    --workdir /workspace --entrypoint /usr/bin/python3 "$image" -I -B "$entry" native /freeze.json --sha "$sha" \
    >"$out/native-console.txt" 2>&1 || status=$?
printf '%s\n' "$status" >"$out/exit-code.txt"
existing="$(docker ps -aq --filter "label=nerofactor.sphere-v2-development=$name")"
if test -n "$existing"; then
    docker rm --force "$existing" >"$out/container-cleanup.txt"
fi
test -z "$(docker ps -aq --filter "label=nerofactor.sphere-v2-development=$name")"
printf 'absent\n' >"$out/container-absent.txt"
exit "$status"
