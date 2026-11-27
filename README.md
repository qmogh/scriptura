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

`data/` is not committed.
