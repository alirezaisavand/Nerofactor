#!/usr/bin/env bash
# One separately approved Cat Gate 18 reference, matched histories and held evaluation.
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
: "${CAT_CONFIRM_SOURCE:?}" "${CAT_CONFIRM_V2_AUTH:?}"
test "$(id -u)" -ne 0
test "$(realpath "$CAT_CONFIRM_SOURCE")" = "$CAT_CONFIRM_SOURCE"
test "$(realpath "$CAT_CONFIRM_V2_AUTH")" = "$CAT_CONFIRM_V2_AUTH"
cd "$CAT_CONFIRM_SOURCE"
test -z "$(git status --porcelain)"
commit=$(git rev-parse HEAD)
freeze=docs/protocols/CAT_INDEPENDENT_CONFIRMATION_GATE18_V2.freeze.json
sha=$(sha256sum "$freeze" | cut -d' ' -f1)
auth_sha=$(sha256sum "$CAT_CONFIRM_V2_AUTH" | cut -d' ' -f1)
args=(--commit "$commit" --freeze-sha256 "$sha" --authorization-sha256 "$auth_sha")
spec=$(python3 -B experiments/cat_confirmation_gate18_v2.py preflight "${args[@]}" --authorization "$CAT_CONFIRM_V2_AUTH")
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
for entry in "${settings[@]:2}"; do
    IFS=$'\t' read -r host native <<< "$entry"
    mounts+=(--mount "type=bind,src=$host,dst=$native,readonly")
done
test "$(df -B1 --output=avail "$(dirname "$out")" | tail -1)" -ge $((26*1024**3))
mkdir "$out"
cp "$CAT_CONFIRM_V2_AUTH" "$out/authorization.json"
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
        label=$(docker inspect --format '{{ index .Config.Labels "nerofactor.cat-confirmation-gate18" }}' "$id")
        test "$label" = "$name"
        docker rm --force "$id" >>"$out/cleanup.txt" 2>&1
    fi
    test -z "$(docker ps -aq --filter "name=^/$name$")"
    printf 'absent\n' >"$out/$phase-container-absent.txt"
}
trap cleanup_owned EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
verification=()
for phase in reference Final-Chart Final-Ambient K1 held; do
    name="$(basename "$out")-$phase"
    extra=()
    if test "$phase" != reference; then
        extra+=(--mount "type=bind,src=$out/reference,dst=/reference,readonly"
                --mount "type=bind,src=$out/reference,dst=/outputs/reference,readonly"
                --mount "type=bind,src=$out/reference-verification.json,dst=/reference-verification.json,readonly"
                --mount "type=bind,src=$out/reference-verification.json,dst=/outputs/reference-verification.json,readonly")
    fi
    case "$phase" in
        reference) outer=10800; inner=10740 ;;
        Final-Chart|Final-Ambient|K1) outer=9000; inner=8940 ;;
        held)
            outer=7200; inner=7140
            for arm in Final-Chart Final-Ambient K1; do
                extra+=(--mount "type=bind,src=$out/$arm,dst=/endpoints/$arm,readonly"
                        --mount "type=bind,src=$out/$arm,dst=/outputs/$arm,readonly")
            done
            ;;
    esac
    code=0
    printf 'Cat Gate 18 v2 %s console is at %s/%s-console.txt\n' "$phase" "$out" "$phase"
    timeout --foreground --signal=TERM --kill-after=30s "${outer}s" \
        docker run --rm --pull=never --init --cidfile "$out/$phase.cid" \
        --name "$name" --label "nerofactor.cat-confirmation-gate18=$name" \
        --user "$(id -u):$(id -g)" --gpus device=0 --network none --read-only --cap-drop ALL \
        --security-opt no-new-privileges:true --memory 64g --memory-swap 64g --cpus 4 --pids-limit 128 \
        --shm-size 2g --ulimit core=0 --tmpfs /tmp:rw,nosuid,nodev,noexec,size=256m \
        --env HOME=/tmp --env XDG_CACHE_HOME=/tmp --env OMP_NUM_THREADS=4 --env OPENBLAS_NUM_THREADS=4 \
        --env MKL_NUM_THREADS=4 --mount "type=bind,src=$CAT_CONFIRM_SOURCE,dst=/workspace,readonly" \
        --mount "type=bind,src=$out/authorization.json,dst=/authorization.json,readonly" \
        --mount "type=bind,src=$out,dst=/outputs" "${mounts[@]}" "${extra[@]}" \
        --workdir /workspace --entrypoint /usr/bin/timeout "$image" \
        --signal=TERM --kill-after=20s "${inner}s" /usr/bin/python3 -I -B /workspace/experiments/cat_confirmation_gate18_v2.py \
        "$phase" "${args[@]}" "${verification[@]}" >"$out/$phase-console.txt" 2>&1 || code=$?
    printf '%s\n' "$code" >"$out/$phase-exit-code.txt"
    cleanup_owned
    name=''
    if test "$code" -ne 0; then tail -60 "$out/$phase-console.txt" >&2; exit "$code"; fi
    timeout --foreground --signal=TERM --kill-after=20s 600s \
        python3 -B experiments/cat_confirmation_gate18_v2.py "verify-$phase" "${args[@]}" "${verification[@]}"
    if test "$phase" = reference; then
        verification=(--reference-verification-sha256 "$(sha256sum "$out/reference-verification.json" | cut -d' ' -f1)")
    fi
done
trap - EXIT
MPLCONFIGDIR=/tmp/cat-gate18-matplotlib timeout --foreground --signal=TERM --kill-after=20s 2400s \
    python3 -B experiments/cat_confirmation_gate18_v2.py analyze "${args[@]}" "${verification[@]}"
