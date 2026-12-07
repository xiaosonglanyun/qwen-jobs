#!/bin/sh
set -eu
[ "$#" = 2 ]
snapshot=$1
dest=$2
case "$dest" in /*) ;; *) echo 'Use an absolute new destination.' >&2; exit 2;; esac
[ ! -e "$dest" ] && [ ! -L "$dest" ] || { echo "Refusing to overwrite $dest" >&2; exit 2; }
(cd "$snapshot" && sha256sum --quiet -c SHA256SUMS)
mkdir -m 700 -- "$dest"
cp -a "$snapshot/." "$dest/"
(cd "$dest" && sha256sum --quiet -c SHA256SUMS)
echo "Restored and verified snapshot at $dest; nothing was started."
