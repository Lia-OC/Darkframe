#!/usr/bin/env bash
# Prepare the small sample set the test-suite expects (skipped when absent).
#   tools/make_qa_samples.sh "/c/Users/you/Pictures/DSLR"
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${1:-${HOME}/Pictures/DSLR}"
OUT="$ROOT/qa/sample_images"
mkdir -p "$OUT"
i=0
for f in "$SRC"/*.NEF "$SRC"/*.nef; do
  [ -f "$f" ] || continue
  cp "$f" "$OUT/"
  i=$((i+1))
  [ "$i" -ge 2 ] && break
done
# any small raster image for the non-RAW path
for f in "$SRC"/*.JPG "$SRC"/*.jpg "$SRC"/*.PNG "$SRC"/*.png; do
  [ -f "$f" ] || continue
  cp "$f" "$OUT/sample.${f##*.}"
  break
done
ls -la "$OUT"
