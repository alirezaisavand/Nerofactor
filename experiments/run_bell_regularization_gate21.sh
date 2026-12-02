#!/usr/bin/env bash
# One separately approved Gate 21 diffuse-white ablation.
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
: "${BELL_REGULARIZATION_SOURCE:?}" "${BELL_REGULARIZATION_AUTH:?}"
test "$(id -u)" -ne 0
test "$(realpath "$BELL_REGULARIZATION_SOURCE")" = "$BELL_REGULARIZATION_SOURCE"
test "$(realpath "$BELL_REGULARIZATION_AUTH")" = "$BELL_REGULARIZATION_AUTH"
cd "$BELL_REGULARIZATION_SOURCE"
test -z "$(git status --porcelain)"
commit=$(git rev-parse HEAD)
freeze=docs/protocols/BELL_REGULARIZATION_GATE21_V1.freeze.json
sha=$(sha256sum "$freeze" | cut -d' ' -f1)
auth_sha=$(sha256sum "$BELL_REGULARIZATION_AUTH" | cut -d' ' -f1)
args=(--commit "$commit" --freeze-sha256 "$sha" --authorization-sha256 "$auth_sha")
spec=$(python3 -B experiments/bell_regularization_gate21.py preflight "${args[@]}" --authorization "$BELL_REGULARIZATION_AUTH")
mapfile -t settings <<< "$spec"
out=${settings[0]}
image=${settings[1]}
test "$(docker image inspect --format '{{.Id}}' "$image")" = "$image"
test "$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)" = 'NVIDIA A100 80GB PCIe'
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
for label in nerofactor.bell-regularization-gate21 nerofactor.bell-joint-gate20 nerofactor.bell-geometry-tensor-gate19 nerofactor.cat-confirmation-gate18 nerofactor.bell-tensor-gate16 nerofactor.bell-illumination-gate15 nerofactor.bell-relight-gate14 nerofactor.bell-material-gate13 nerofactor.bell-geometry nerofactor.donut-recovery; do
    test -z "$(docker ps -q --filter "label=$label")"
done
mounts=()
for entry in "${settings[@]:2}"; do
    IFS=$'\t' read -r host native <<< "$entry"
    mounts+=(--mount "type=bind,src=$host,dst=$native,readonly")
done
test "$(df -B1 --output=avail "$(dirname "$out")" | tail -1)" -ge $((9*1024**3))
mkdir "$out"
cp "$BELL_REGULARIZATION_AUTH" "$out/authorization.json"
cp "$freeze" "$out/freeze.json"
test "$(sha256sum "$out/authorization.json" | cut -d' ' -f1)" = "$auth_sha"
test "$(sha256sum "$out/freeze.json" | cut -d' ' -f1)" = "$sha"
printf '%s\n' "$image" >"$out/image-id.txt"
name=''
cleanup_owned() {
    if test -z "$name"; then return; fi
    local id label
    id=$(docker ps -aq --filter "name=^/$name$")
    if test -n "$id"; then
        label=$(docker inspect --format '{{ index .Config.Labels "nerofactor.bell-regularization-gate21" }}' "$id")
        test "$label" = "$name"
        docker rm --force "$id" >>"$out/cleanup.txt" 2>&1
    fi
    test -z "$(docker ps -aq --filter "name=^/$name$")"
    printf 'absent\n' >"$out/$phase-container-absent.txt"
}
trap cleanup_owned EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for phase in Final-Ambient-Joint held; do
    name="$(basename "$out")-$phase"
    extra=()
    case "$phase" in
        Final-Ambient-Joint) outer=9000; inner=8940 ;;
        held)
            outer=7200; inner=7140
            for arm in Final-Ambient-Joint; do
                extra+=(--mount "type=bind,src=$out/$arm,dst=/endpoints/$arm,readonly"
                        --mount "type=bind,src=$out/$arm,dst=/outputs/$arm,readonly")
            done
            ;;
    esac
    code=0
    printf 'Gate 21 %s console is at %s/%s-console.txt\n' "$phase" "$out" "$phase"
    timeout --foreground --signal=TERM --kill-after=30s "${outer}s" \
        docker run --rm --pull=never --init --cidfile "$out/$phase.cid" \
        --name "$name" --label "nerofactor.bell-regularization-gate21=$name" \
        --user "$(id -u):$(id -g)" --gpus device=0 --network none --read-only --cap-drop ALL \
        --security-opt no-new-privileges:true --memory 64g --memory-swap 64g --cpus 4 --pids-limit 128 \
        --shm-size 2g --ulimit core=0 --tmpfs /tmp:rw,nosuid,nodev,noexec,size=256m \
        --env HOME=/tmp --env XDG_CACHE_HOME=/tmp --env OMP_NUM_THREADS=4 --env OPENBLAS_NUM_THREADS=4 \
        --env MKL_NUM_THREADS=4 --mount "type=bind,src=$BELL_REGULARIZATION_SOURCE,dst=/workspace,readonly" \
        --mount "type=bind,src=$out/authorization.json,dst=/authorization.json,readonly" \
        --mount "type=bind,src=$out,dst=/outputs" "${mounts[@]}" "${extra[@]}" \
        --workdir /workspace --entrypoint /usr/bin/timeout "$image" \
        --signal=TERM --kill-after=20s "${inner}s" /usr/bin/python3 -I -B /workspace/experiments/bell_regularization_gate21.py \
        "$phase" "${args[@]}" >"$out/$phase-console.txt" 2>&1 || code=$?
    printf '%s\n' "$code" >"$out/$phase-exit-code.txt"
    cleanup_owned
    name=''
    if test "$code" -ne 0; then tail -60 "$out/$phase-console.txt" >&2; exit "$code"; fi
    timeout --foreground --signal=TERM --kill-after=20s 600s \
        python3 -B experiments/bell_regularization_gate21.py "verify-$phase" "${args[@]}"
done
trap - EXIT
MPLCONFIGDIR=/tmp/bell-gate21-matplotlib timeout --foreground --signal=TERM --kill-after=20s 2400s \
    python3 -B experiments/bell_regularization_gate21.py analyze "${args[@]}"
