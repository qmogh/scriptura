"""Join WEB chapter files into one training corpus.

    python scripts/build_corpus.py bible   # all 66 books
    python scripts/build_corpus.py torah   # Genesis-Deuteronomy

Keeps book titles and "Chapter N." lines so the model sees structure.
Strips BOMs, trailing spaces, and non-breaking spaces. Chapters are separated by a blank line.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/bible"
# text -> (book codes to keep, or None for all; expected chapter count)
TEXTS = {"bible": (None, 1189), "torah": ({"GEN", "EXO", "LEV", "NUM", "DEU"}, 187)}
text = sys.argv[1]
books, expected = TEXTS[text]
OUT = ROOT / "data/processed" / text / "corpus.txt"

# Filenames sort in canonical order: engwebp_<book#>_<BOOK>_<zero-padded chapter>_read.txt
files = sorted(p for p in RAW.glob("engwebp_*_read.txt")
               if "_000_" not in p.name and (books is None or p.name.split("_")[2] in books))
assert len(files) == expected, f"expected {expected} chapters, got {len(files)}"

chapters = []
for p in files:
    raw = p.read_text(encoding="utf-8").lstrip("﻿").replace("\xa0", " ")
    chapters.append("\n".join(line.rstrip() for line in raw.strip().splitlines()))

corpus = "\n\n".join(chapters) + "\n"
assert corpus.startswith("The First Book of Moses") and "﻿" not in corpus
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(corpus, encoding="utf-8")
print(f"wrote {OUT.relative_to(ROOT)}: {len(chapters)} chapters, {len(corpus):,} chars, {len(corpus.split()):,} words, {len(set(corpus))} distinct chars")
