#!/usr/bin/env bash
# Explicitly export large local dependencies; never invoked by install/replay.
set -euo pipefail
[[ $# == 1 && $1 == /* && ! -e $1 && ! -L $1 ]] || { echo "Give an absolute, new output directory" >&2; exit 2; }
out=$1
base=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
field() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$base/runtime-lock.json" "$1"; }
repo=${TINYGRAD_DIR:-$HOME/repos/tinygrad}
weights=${QWEN_GGUF:-$HOME/models/$(field gguf_basename)}
fw=${QWEN_FW_DIR:-$HOME/.cache/tinygrad/downloads/fw}
tag=$(field image_tag)
if [[ $(git -C "$repo" rev-parse HEAD) != "$(field tinygrad_checkout_commit)" || -n $(git -C "$repo" status --porcelain --untracked-files=normal) ]]; then
 echo "Tinygrad source is dirty or does not match the pinned commit." >&2; exit 2
fi
if [[ ! -f $weights || $(stat -c %s "$weights") != "$(field gguf_bytes)" ]]; then
 echo "GGUF not found or wrong length." >&2; exit 2
fi
if [[ ! -d $fw || -n $(find "$fw" ! -type f ! -type d -print -quit) ]]; then
 echo "Firmware cache missing or includes non-regular entries." >&2; exit 2
fi
if [[ $(docker --context rootless image inspect "$tag" --format '{{.Id}}') != "$(field image_id)" ]]; then
 echo "Docker image ID does not match the pin." >&2; exit 2
fi
umask 077
mkdir -- "$out"
git -C "$repo" bundle create "$out/tinygrad.bundle" HEAD
docker --context rootless image save -o "$out/hip-image.tar" "$tag"
tar -C "$fw" -cf "$out/amd-firmware.tar" .
cp --sparse=always "$weights" "$out/model.gguf"
cp "$base/runtime-lock.json" "$out/"
(cd "$out" && sha256sum tinygrad.bundle hip-image.tar amd-firmware.tar model.gguf runtime-lock.json > SHA256SUMS && sha256sum --quiet -c SHA256SUMS)
echo "Export verified: $out. Transfer it separately from Git."
