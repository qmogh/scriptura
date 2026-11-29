"""Join one text's raw files into a training corpus: one chapter per block, blocks separated by a blank line.

    python scripts/build_corpus.py bible   # WEB, all 66 books
    python scripts/build_corpus.py torah   # WEB, Genesis-Deuteronomy
    python scripts/build_corpus.py quran   # Pickthall, 114 surahs

Keeps heading lines so the model sees structure. Strips BOMs, trailing spaces, and non-breaking spaces.
"""
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def clean(raw):
    raw = raw.lstrip("﻿").replace("\xa0", " ")
    return "\n".join(line.rstrip() for line in raw.strip().splitlines())


def web_chapters(books):
    # Filenames sort in canonical order: engwebp_<book#>_<BOOK>_<zero-padded chapter>_read.txt
    files = sorted(p for p in (ROOT / "data/raw/bible").glob("engwebp_*_read.txt")
                   if "_000_" not in p.name and (books is None or p.name.split("_")[2] in books))
    return [clean(p.read_text(encoding="utf-8")) for p in files]


def tanzil_chapters():
    # Lines are "surah|verse|text"; the file ends with a "#" comment block.
    surahs = defaultdict(list)
    for line in (ROOT / "data/raw/quran/en.pickthall.tanzil.txt").read_text(encoding="utf-8").splitlines():
        if line[:1].isdigit():
            s, _, verse = line.split("|", 2)
            surahs[int(s)].append(verse)
    # ponytail: "Surah N." is added by us (Tanzil has no headings), mirroring WEB's "Chapter N."
    return [clean(f"Surah {s}.\n" + "\n".join(surahs[s])) for s in sorted(surahs)]


# text -> (chapter loader, expected chapter count, expected opening)
TEXTS = {
    "bible": (lambda: web_chapters(None), 1189, "The First Book of Moses"),
    "torah": (lambda: web_chapters({"GEN", "EXO", "LEV", "NUM", "DEU"}), 187, "The First Book of Moses"),
    "quran": (tanzil_chapters, 114, "Surah 1.\nIn the name of Allah"),
}
text = sys.argv[1]
load, expected, opening = TEXTS[text]
chapters = load()
assert len(chapters) == expected, f"expected {expected} chapters, got {len(chapters)}"

corpus = "\n\n".join(chapters) + "\n"
assert corpus.startswith(opening) and "﻿" not in corpus
OUT = ROOT / "data/processed" / text / "corpus.txt"
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(corpus, encoding="utf-8")
print(f"wrote {OUT.relative_to(ROOT)}: {len(chapters)} chapters, {len(corpus):,} chars, {len(corpus.split()):,} words, {len(set(corpus))} distinct chars")
