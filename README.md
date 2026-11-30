# scriptura

As a learning experiment, I'm training a small language model on scripture! One model per text, for now.

## Rules

To make it interesting, and faithfully a learning project, here are my rules:

1. No pretrained weights.
2. No pretrained tokenizer.
3. No training data beyond the scripture itself, and no synthetic Q&A.
4. Public-domain texts only.
5. Separate weights for each text.
6. Every training run can be reproduced from a committed config.
7. Training and inference run locally.

## Getting the data

    ./scripts/fetch_bible.sh

This downloads the World English Bible (66-book Protestant canon) plain-text chapter files from ebible.org into `data/raw/bible/` and checks them against a pinned sha256. ebible.org rebuilds these files from time to time. If the check fails, the source text has changed, and the pin should only be updated on purpose.

    ./scripts/fetch_quran.sh

This downloads Pickthall's English translation of the Quran (1930) from the Tanzil Project into `data/raw/quran/`, one verse per line, pinned by sha256. The translation is public domain. Tanzil's terms allow non-commercial use only.

    ./scripts/fetch_gita.sh

This downloads Edwin Arnold's verse translation of the Bhagavad Gita, *The Song Celestial* (1885, public domain), from Project Gutenberg (#2388) into `data/raw/gita/`, pinned by sha256.

    python3 scripts/build_corpus.py bible
    python3 scripts/build_corpus.py torah
    python3 scripts/build_corpus.py quran
    python3 scripts/build_corpus.py gita

This joins the 1,189 chapters, in canonical order, into `data/processed/bible/corpus.txt`. Book and chapter headings stay in. Byte-order marks, trailing spaces and non-breaking spaces are removed. The Bible corpus is about 760k words. The Torah corpus is Genesis through Deuteronomy from the same translation: 187 chapters, about 149k words. The Quran corpus is 114 surahs, about 155k words. Tanzil has no headings, so each surah gets a `Surah N.` line. The Gita corpus is 18 chapters, about 19k words. Gutenberg's license, Arnold's preface, the chapter-closing lines and footnote markers are removed, and so are stanza breaks, because a blank line marks a chapter boundary.

## Tokenizer

    pip install -r requirements.txt
    python scripts/train_tokenizer.py bible
    python scripts/train_tokenizer.py torah
    python scripts/train_tokenizer.py quran
    python scripts/train_tokenizer.py gita

This trains a byte-level BPE tokenizer from scratch on the corpus, and saves it next to the corpus. The Bible gets 4,096 tokens. The smaller Torah and Quran get 2,048 each, and the Gita gets 1,024. The `tokenizers` library supplies the algorithm only. Every merge is learned from the corpus. Training is deterministic and takes about a second.

## Training

    python scripts/train.py configs/bible.json
    python scripts/train.py configs/torah.json
    python scripts/train.py configs/quran.json
    python scripts/train.py configs/gita.json
    python scripts/sample.py runs/bible "The LORD is my shepherd"

`configs/bible.json` holds every setting for the run. It trains a 12M-parameter GPT, written from scratch in PyTorch, on every chapter except each 20th, which is held out for validation. The checkpoint with the best validation loss is saved to `runs/bible/ckpt.pt`, along with the config and a log. On Apple Silicon, training uses the GPU (MPS). Runs are seeded, but MPS doesn't guarantee bit-identical results between runs.

## Compare

    python scripts/serve.py

Then open http://127.0.0.1:8000. Type the start of a passage and all four models continue it side by side. Each model only continues text in the voice of its scripture. None of them answer questions. The server runs locally and only listens on 127.0.0.1.

### Results

Validation loss is measured on held-out chapters. Lower is better. Losses only compare within one text: each text has its own tokenizer and held-out chapters.

| Run | Command | Params | Best val | At iter |
|-----|---------|--------|----------|---------|
| bible | `python scripts/train.py configs/bible.json` | 12.3M | 3.093 | 3750 |
| bible-small | `... out_dir=runs/bible-small n_layer=4 n_head=4 n_embd=256` | 4.3M | 3.083 | 5000 (still improving) |
| bible-drop3 | `... out_dir=runs/bible-drop3 dropout=0.3` | 12.3M | **3.042** | 4500 |
| bible-small-drop3 | `... out_dir=runs/bible-small-drop3 n_layer=4 n_head=4 n_embd=256 dropout=0.3 max_iters=10000` | 4.3M | 3.057 | 10000 (still improving) |
| torah | `python scripts/train.py configs/torah.json` | 3.7M | 3.559 | 1000 |
| quran | `python scripts/train.py configs/quran.json` | 3.7M | 3.503 | 2000 (still improving) |
| gita | `python scripts/train.py configs/gita.json` | 0.8M | 4.749 | 425 |

`data/` and `runs/` are not committed.
