"""Join WEB chapter files into one training corpus.

Keeps book titles and "Chapter N." lines so the model sees structure.
Strips BOMs, trailing spaces, and non-breaking spaces. Chapters are separated by a blank line.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/bible"
OUT = ROOT / "data/processed/bible/corpus.txt"

# Filenames sort in canonical order: engwebp_<book#>_<BOOK>_<zero-padded chapter>_read.txt
files = sorted(p for p in RAW.glob("engwebp_*_read.txt") if "_000_" not in p.name)
assert len(files) == 1189, f"expected 1189 chapters, got {len(files)}"

chapters = []
for p in files:
    text = p.read_text(encoding="utf-8").lstrip("﻿").replace("\xa0", " ")
    chapters.append("\n".join(line.rstrip() for line in text.strip().splitlines()))

corpus = "\n\n".join(chapters) + "\n"
assert corpus.startswith("The First Book of Moses") and "﻿" not in corpus
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(corpus, encoding="utf-8")
print(f"wrote {OUT.relative_to(ROOT)}: {len(chapters)} chapters, {len(corpus):,} chars, {len(corpus.split()):,} words, {len(set(corpus))} distinct chars")
