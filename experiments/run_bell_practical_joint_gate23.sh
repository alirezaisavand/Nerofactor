#!/usr/bin/env bash
set -euo pipefail
if test $# -eq 0; then
    exec timeout --foreground --signal=TERM --kill-after=30s 29400s bash "$0" --bounded
fi
test "$#" -eq 1 && test "$1" = --bounded
: "${BELL_PRACTICAL_JOINT_SOURCE:?}" "${BELL_PRACTICAL_JOINT_AUTH:?}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$BELL_PRACTICAL_JOINT_SOURCE"
test "$(id -u)" -ne 0
test -z "$(git status --porcelain)"
commit=$(git rev-parse HEAD)
freeze=docs/protocols/BELL_PRACTICAL_JOINT_GATE23_V2.freeze.json
sha=$(sha256sum "$freeze" | cut -d' ' -f1)
auth_sha=$(sha256sum "$BELL_PRACTICAL_JOINT_AUTH" | cut -d' ' -f1)
entry=experiments/bell_practical_joint_gate23.py
args=(--commit "$commit" --freeze-sha256 "$sha" --authorization-sha256 "$auth_sha")
spec=$(python3 -B "$entry" preflight "${args[@]}" --authorization "$BELL_PRACTICAL_JOINT_AUTH")
mapfile -t lines <<<"$spec"
out=${lines[0]}
image=${lines[1]}
declare -A roots
for line in "${lines[@]:2}"; do
    IFS=$'\t' read -r key host <<<"$line"
    roots[$key]=$host
done
test "$(docker image inspect --format '{{.Id}}' "$image")" = "$image"
test "$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)" = 'NVIDIA A100 80GB PCIe'
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
test -z "$(docker ps -q --filter label=nerofactor.bell-practical-joint-gate23)"
test "$(df -B1 --output=avail "$(dirname "$out")" | tail -1)" -ge $((11*1024**3))
mkdir "$out"
cp "$BELL_PRACTICAL_JOINT_AUTH" "$out/authorization.json"
cp "$freeze" "$out/freeze.json"
printf '%s\n' "$image" >"$out/image-id.txt"
name=
collect_fitting_output() {
    if test "${phase:-}" = Final-Ambient-Joint && test -d "$out/fitting-worker/Final-Ambient-Joint"; then
        test ! -e "$out/Final-Ambient-Joint"
        # Same-filesystem rename preserves native receipts, bytes and partial evidence.
        mv "$out/fitting-worker/Final-Ambient-Joint" "$out/Final-Ambient-Joint"
        printf 'same-filesystem rename; native identities unchanged\n' >"$out/fitting-output-collection.txt"
    fi
}
cleanup() {
    if test -z "$name"; then return; fi
    local id label
    id=$(docker ps -aq --filter "name=^/$name$")
    if test -n "$id"; then
        label=$(docker inspect --format '{{ index .Config.Labels "nerofactor.bell-practical-joint-gate23" }}' "$id")
        test "$label" = "$name"
        docker rm --force "$id" >>"$out/cleanup.txt" 2>&1
    fi
    test -z "$(docker ps -aq --filter "name=^/$name$")"
    printf 'absent\n' >"$out/$phase-container-absent.txt"
    collect_fitting_output
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for phase in reference compatibility Final-Ambient-Joint held; do
    output_root=$out
    mounts=(--mount "type=bind,src=${roots[data]},dst=/inputs/data,readonly")
    case "$phase" in
        reference)
            seconds=3600
            for key in oracle third; do mounts+=(--mount "type=bind,src=${roots[$key]},dst=/inputs/$key,readonly"); done
            ;;
        compatibility)
            seconds=600
            mounts+=(--mount "type=bind,src=$out/reference,dst=/inputs/reference,readonly")
            ;;
        Final-Ambient-Joint)
            seconds=9000
            output_root="$out/fitting-worker"
            mkdir "$output_root"
            mounts+=(--mount "type=bind,src=$out/admitted-compatibility,dst=/inputs/compatibility,readonly")
            ;;
        held)
            seconds=10800
            for key in oracle audit; do mounts+=(--mount "type=bind,src=${roots[$key]},dst=/inputs/$key,readonly"); done
            mounts+=(--mount "type=bind,src=$out/Final-Ambient-Joint,dst=/inputs/endpoint,readonly")
            ;;
    esac
    name="$(basename "$out")-$phase"
    code=0
    printf 'Gate 23 %s console is at %s/%s-console.txt\n' "$phase" "$out" "$phase"
    timeout --foreground --signal=TERM --kill-after=30s "${seconds}s" \
      docker run --rm --pull=never --init --name "$name" --label "nerofactor.bell-practical-joint-gate23=$name" \
      --cidfile "$out/$phase.cid" --user "$(id -u):$(id -g)" --gpus device=0 --network none --read-only \
      --cap-drop ALL --security-opt no-new-privileges:true --memory 64g --memory-swap 64g --cpus 4 --pids-limit 128 \
      --shm-size 2g --ulimit core=0 --tmpfs /tmp:rw,nosuid,nodev,noexec,size=256m \
      --env HOME=/tmp --env XDG_CACHE_HOME=/tmp --env OMP_NUM_THREADS=4 --env OPENBLAS_NUM_THREADS=4 --env MKL_NUM_THREADS=4 \
      --mount "type=bind,src=$BELL_PRACTICAL_JOINT_SOURCE,dst=/workspace,readonly" \
      --mount "type=bind,src=$BELL_PRACTICAL_JOINT_AUTH,dst=/authorization.json,readonly" \
      --mount "type=bind,src=$output_root,dst=/outputs" "${mounts[@]}" \
      --workdir /workspace --entrypoint /usr/bin/timeout "$image" --signal=TERM --kill-after=20s "$((seconds-60))s" \
      /usr/bin/python3 -I -B "/workspace/$entry" "$phase" "${args[@]}" >"$out/$phase-console.txt" 2>&1 || code=$?
    printf '%s\n' "$code" >"$out/$phase-exit-code.txt"
    cleanup
    name=
    if test "$code" -ne 0; then tail -50 "$out/$phase-console.txt" >&2; exit "$code"; fi
    timeout --foreground --kill-after=20s 600s python3 -B "$entry" "verify-$phase" "${args[@]}"
    if test "$phase" = compatibility; then
        mkdir "$out/admitted-compatibility"
        cp "$out/compatibility/public-admission.json" "$out/admitted-compatibility/"
        cp "$out/compatibility/public-identity.json" "$out/admitted-compatibility/"
    fi
done
MPLCONFIGDIR=/tmp/gate23-figures timeout --foreground --kill-after=20s 2400s python3 -B "$entry" analyze "${args[@]}"
