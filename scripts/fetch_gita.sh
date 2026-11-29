#!/usr/bin/env bash
# The Bhagavad Gita, Edwin Arnold's "The Song Celestial" (1885, public domain), Project Gutenberg #2388.
# Fetched from the pglaf.org mirror because gutenberg.org rate-limits scripted downloads.
# Pinned by sha256: a mismatch means the source text changed.
set -euo pipefail
cd "$(dirname "$0")/.."
URL=https://gutenberg.pglaf.org/2/3/8/2388/2388.txt
SHA256=b256af6e93a367aad2ebbf06dad461b09870568928f2995cef8da3a1c7c1f92d
OUT=data/raw/gita/pg2388.txt

mkdir -p data/raw/gita data/processed/gita
[ -f "$OUT" ] || curl -fsSL -o "$OUT" "$URL"
echo "$SHA256  $OUT" | shasum -a 256 -c -
n=$(grep -cE '^ *CHAPTER [IVXL]+[[:space:]]*$' "$OUT")
[ "$n" -eq 18 ] || { echo "expected 18 chapters, got $n" >&2; exit 1; }
echo "ok: $n chapters in $OUT"
