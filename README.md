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

    python3 scripts/build_corpus.py

This joins the 1,189 chapters, in canonical order, into `data/processed/bible/corpus.txt`. Book and chapter headings stay in. Byte-order marks, trailing spaces and non-breaking spaces are removed. The result is about 760k words using 78 distinct characters.

## Tokenizer

    pip install -r requirements.txt
    python scripts/train_tokenizer.py

This trains a byte-level BPE tokenizer from scratch on the corpus, with a 4,096-token vocabulary, and saves it to `data/processed/bible/tokenizer.json`. The `tokenizers` library supplies the algorithm only. Every merge is learned from the corpus. Training is deterministic and takes about a second.

`data/` is not committed.
