#!/usr/bin/env bash
# The Quran, Pickthall's English translation (1930; public domain in the US since 2026, in the UK since 2007).
# Verse-per-line text from the Tanzil Project, whose terms allow non-commercial use only.
# Pinned by sha256: a mismatch means the source text changed.
set -euo pipefail
cd "$(dirname "$0")/.."
URL='https://tanzil.net/trans/?transID=en.pickthall&type=txt-2'
SHA256=4aabbfa9d96796f5a6b0217d2c39dce1a3084f772bf6f2650e37082a774e3cc7
OUT=data/raw/quran/en.pickthall.tanzil.txt

mkdir -p data/raw/quran data/processed/quran
[ -f "$OUT" ] || curl -fsSL -o "$OUT" "$URL"
echo "$SHA256  $OUT" | shasum -a 256 -c -
n=$(grep -c '^[0-9]*|[0-9]*|' "$OUT")
[ "$n" -eq 6236 ] || { echo "expected 6236 verses, got $n" >&2; exit 1; }
echo "ok: $n verses in $OUT"
