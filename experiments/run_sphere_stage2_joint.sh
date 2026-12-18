#!/usr/bin/env bash
set -euo pipefail
: "${SPHERE_STAGE2_JOINT_AUTH:?}"
source="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$source"
test "$(id -u)" -ne 0
test -z "$(git status --porcelain)"
entry=experiments/run_sphere_stage2_joint.py
freeze=docs/protocols/SPHERE_STAGE2_AMBIENT_JOINT_PAIR_V1.freeze.json
commit=$(git rev-parse HEAD)
sha=$(sha256sum "$freeze" | cut -d' ' -f1)
auth=$(realpath "$SPHERE_STAGE2_JOINT_AUTH")
auth_sha=$(sha256sum "$auth" | cut -d' ' -f1)
server=$(tmux display-message -p '#{pid}')
read -r ppid tty < <(ps -o ppid=,tty= -p "$server")
test "$ppid" = 1 && test "$tty" = '?'
test "$(cat "/proc/$server/cgroup")" != "$(cat "/proc/$$/cgroup")"
args=(--commit "$commit" --freeze-sha256 "$sha" --authorization-sha256 "$auth_sha")
settings="$(/home/isavand/farima/bin/python3 -B "$entry" preflight "${args[@]}" --authorization "$auth")"
mapfile -t lines <<< "$settings"
test "${#lines[@]}" -eq 8
out=${lines[0]} image=${lines[1]}
[[ $out == /* && $image =~ ^sha256:[a-f0-9]{64}$ ]]
for i in 2 3 4 5 6 7; do [[ ${lines[i]} == /* && ${lines[i]} != *,* && ! ${lines[i]} =~ [[:cntrl:]] ]]; done
test "$(docker image inspect --format '{{.Id}}' "$image")" = "$image"
test "$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)" = 'NVIDIA A100 80GB PCIe'
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
test -z "$(docker ps -q --filter label=nerofactor.sphere-stage2-joint)"
test "$(df -B1 --output=avail "$(dirname "$out")" | tail -1)" -ge $((25*1024**3))
mkdir "$out"
cp "$auth" "$out/authorization.json"
cp "$freeze" "$out/freeze.json"
printf '%s\n' "$image" > "$out/image-id.txt"
printf '%s\n' "$server" > "$out/tmux-server.pid"
# The durable execution script is bound to the same source and arguments.
# Its generation is a launcher transport only, never a scientific source change.
command_file="$out/host-arguments.sh"
{
    printf 'source_commit=%q\nauth_sha=%q\nfreeze_sha=%q\nsource_path=%q\noutput=%q\nimage=%q\n' "$commit" "$auth_sha" "$sha" "$source" "$out" "$image"
    printf 'data_N=%q\nheld_N=%q\ndata_T=%q\nheld_T=%q\nhdr=%q\noracle=%q\n' "${lines[2]}" "${lines[3]}" "${lines[4]}" "${lines[5]}" "${lines[6]}" "${lines[7]}"
} > "$command_file"
tmux new-session -d -s "$(basename "$out")" timeout --foreground --signal=TERM --kill-after=30s 72000s bash "$source/experiments/sphere_stage2_joint_phases.sh" "$command_file"
printf 'Sphere Stage-II host log %s\n' "$out/host-console.txt"
