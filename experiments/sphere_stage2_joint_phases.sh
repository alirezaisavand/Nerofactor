#!/usr/bin/env bash
set -euo pipefail
source "$1"
cd "$source_path"
exec >>"$output/host-console.txt" 2>&1
test "$(git rev-parse HEAD)" = "$source_commit"
test -z "$(git status --porcelain)"
test "$(sha256sum "$output/freeze.json" | cut -d' ' -f1)" = "$freeze_sha"
test "$(sha256sum "$output/authorization.json" | cut -d' ' -f1)" = "$auth_sha"
entry=experiments/run_sphere_stage2_joint.py
args=(--commit "$source_commit" --freeze-sha256 "$freeze_sha" --authorization-sha256 "$auth_sha")
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
name= phase= arm=
cleanup() {
    if test -z "$name"; then return; fi
    local id
    id=$(docker ps -aq --filter "name=^/$name$")
    if test -n "$id"; then
        test "$(docker inspect --format '{{ index .Config.Labels "nerofactor.sphere-stage2-joint" }}' "$id")" = "$name"
        docker rm --force "$id" >> "$output/cleanup.txt" 2>&1
    fi
    test -z "$(docker ps -aq --filter "name=^/$name$")"
    printf 'absent\n' > "$output/$arm/$phase-container-absent.txt"
    if test "$phase" = Final-Ambient-Joint && test -d "$output/$arm/fitting-worker/Final-Ambient-Joint"; then
        test ! -e "$output/$arm/Final-Ambient-Joint"
        mv "$output/$arm/fitting-worker/Final-Ambient-Joint" "$output/$arm/Final-Ambient-Joint"
        printf 'same-filesystem rename; native identities unchanged\n' > "$output/$arm/fitting-output-collection.txt"
    fi
}
finalize() {
    local code=$?
    cleanup || code=125
    printf '%s\n' "$code" > "$output/host-exit-code.txt"
    exit "$code"
}
trap finalize EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
run_phase() {
    arm=$1 phase=$2
    local data held output_root seconds code=0
    if test "$arm" = N-A; then data=$data_N; held=$held_N; else data=$data_T; held=$held_T; fi
    mkdir -p "$output/$arm"
    output_root="$output/$arm"
    mounts=(--mount "type=bind,src=$data,dst=/inputs/data,readonly")
    case "$phase" in
        reference) seconds=3600 ;;
        compatibility)
            seconds=600
            mounts+=(--mount "type=bind,src=$output/$arm/reference,dst=/inputs/reference,readonly") ;;
        Final-Ambient-Joint)
            seconds=9000
            output_root="$output/$arm/fitting-worker"
            mkdir "$output_root"
            mounts+=(--mount "type=bind,src=$output/$arm/admitted-compatibility,dst=/inputs/compatibility,readonly") ;;
        held)
            seconds=14400
            mounts+=(--mount "type=bind,src=$held,dst=/inputs/held,readonly"
                     --mount "type=bind,src=$hdr,dst=/inputs/hdr,readonly"
                     --mount "type=bind,src=$oracle,dst=/inputs/oracle,readonly"
                     --mount "type=bind,src=$output/$arm/Final-Ambient-Joint,dst=/inputs/endpoint,readonly")
            if test "$arm" = T-A; then
                mounts+=(--mount "type=bind,src=$output/N-A/held,dst=/inputs/oracle_control,readonly")
            fi ;;
        *) return 2 ;;
    esac
    name="$(basename "$output")-$arm-$phase"
    timeout --foreground --signal=TERM --kill-after=30s "${seconds}s" \
        docker run --rm --pull=never --init --name "$name" --label "nerofactor.sphere-stage2-joint=$name" \
        --cidfile "$output/$arm/$phase.cid" --user "$(id -u):$(id -g)" --gpus device=0 --network none --read-only \
        --cap-drop ALL --security-opt no-new-privileges:true --memory 64g --memory-swap 64g --cpus 4 --pids-limit 128 \
        --shm-size 2g --ulimit core=0 --tmpfs /tmp:rw,nosuid,nodev,noexec,size=256m \
        --env HOME=/tmp --env XDG_CACHE_HOME=/tmp --env OMP_NUM_THREADS=4 --env OPENBLAS_NUM_THREADS=4 --env MKL_NUM_THREADS=4 \
        --mount "type=bind,src=$source_path,dst=/workspace,readonly" \
        --mount "type=bind,src=$output/authorization.json,dst=/authorization.json,readonly" \
        --mount "type=bind,src=$output_root,dst=/outputs" "${mounts[@]}" \
        --workdir /workspace --entrypoint /usr/bin/timeout "$image" --signal=TERM --kill-after=20s "$((seconds-60))s" \
        /usr/bin/python3 -I -B "/workspace/$entry" "$phase" --receiving-arm "$arm" "${args[@]}" \
        > "$output/$arm/$phase-console.txt" 2>&1 || code=$?
    printf '%s\n' "$code" > "$output/$arm/$phase-exit-code.txt"
    cleanup
    name=
    if test "$code" -ne 0; then tail -40 "$output/$arm/$phase-console.txt" >&2; return "$code"; fi
    timeout --foreground --kill-after=30s 600s taskset -c 0-3 /home/isavand/farima/bin/python3 -B "$entry" "verify-$phase" --receiving-arm "$arm" "${args[@]}"
    printf '0\n' > "$output/$arm/$phase-verification-exit-code.txt"
    test "$(du -sb "$output" | cut -f1)" -le $((24*1024**3))
    if test "$phase" = compatibility; then
        mkdir "$output/$arm/admitted-compatibility"
        cp "$output/$arm/compatibility/public-admission.json" "$output/$arm/admitted-compatibility/"
        cp "$output/$arm/compatibility/public-identity.json" "$output/$arm/admitted-compatibility/"
    fi
}
for arm in N-A T-A; do
    run_phase "$arm" reference
    run_phase "$arm" compatibility
done
for arm in N-A T-A; do run_phase "$arm" Final-Ambient-Joint; done
for arm in N-A T-A; do run_phase "$arm" held; done
MPLCONFIGDIR=/tmp timeout --foreground --kill-after=30s 3600s taskset -c 0-3 /home/isavand/farima/bin/python3 -B "$entry" analyze "${args[@]}"
