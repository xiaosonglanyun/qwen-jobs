#!/usr/bin/env bash
set -euo pipefail
d=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo=$(realpath "${TINYGRAD_DIR:-$HOME/repos/tinygrad}")
fw=$(realpath "${QWEN_FW_DIR:-$HOME/.cache/tinygrad/downloads/fw}")
root=$(realpath -m "${QWEN_RESIDENT_ROOT:-$d/resident}")
[[ "$root" == "$d/resident" ]] || { echo "Launcher requires its own resident directory; use the existing launcher for an existing deployment" >&2; exit 2; }
image=${QWEN_HIP_IMAGE:-qwen-hip-resident:local}
echo "Waiting for the local HIP worker image. No GPU or weights in use yet."
for i in $(seq 1 270); do
  docker --context rootless image inspect "$image" >/dev/null 2>&1 && break
  sleep 4
done
docker --context rootless image inspect "$image" >/dev/null
mapfile -t nodes < <(lsusb -d 3801:0001 | awk '{sub(/:$/,"",$4); print "/dev/bus/usb/"$2"/"$4}')
test "${#nodes[@]}" -eq 1
node="${nodes[0]}"
gguf=$(realpath "${QWEN_GGUF:-$HOME/models/qwen3.8-27b-iq4-xs.gguf}")
lock="$HOME/chestnut-runs/pi-math-pilot/pilot.lock"
test -f "$gguf" && test -f "$lock"
exec docker --context rootless run --rm --init -i --pull=never --name qwen-resident-hip --network=none --security-opt=no-new-privileges \
  --device "$node:$node:rw" \
  --mount "type=bind,src=$repo,dst=/tinygrad,readonly" \
  --mount "type=bind,src=$fw,dst=$HOME/.cache/tinygrad/downloads/fw,readonly" \
  --mount "type=bind,src=$gguf,dst=$gguf,readonly" \
  --mount "type=bind,src=$lock,dst=$lock" \
  --mount "type=bind,src=$d,dst=$d" \
  -e "HOME=$HOME" -e "QWEN_RESIDENT_ROOT=$root" -e DEV=USB+AMD:HIP -e ROCM_PATH=/tmp/rocm -e CC=clang-21 -e PYTHONPATH=/tinygrad -e PYTHONDONTWRITEBYTECODE=1 \
  -w /tinygrad "$image" python3 -u "$d/bundle/chestnut-pi-resident.py" serve --gguf "$gguf"
