#!/usr/bin/env bash
# World English Bible (engwebp: 66-book Protestant canon, public domain), plain text chapter files.
# Pinned by sha256: ebible.org regenerates this zip, so a mismatch means the source text changed.
set -euo pipefail
cd "$(dirname "$0")/.."
URL=https://ebible.org/Scriptures/engwebp_readaloud.zip
SHA256=a95effa806047ba66d1a9d48219990a8fb36b349ea3fae2250eb3a4ab44a9df7
ZIP=data/raw/engwebp_readaloud.zip

mkdir -p data/raw/bible data/processed/bible
[ -f "$ZIP" ] || curl -fsSL -o "$ZIP" "$URL"
echo "$SHA256  $ZIP" | shasum -a 256 -c -
unzip -oq "$ZIP" -d data/raw/bible
n=$(ls data/raw/bible/*_read.txt | grep -vc _000_)
[ "$n" -eq 1189 ] || { echo "expected 1189 chapters, got $n" >&2; exit 1; }
echo "ok: $n chapters in data/raw/bible"
