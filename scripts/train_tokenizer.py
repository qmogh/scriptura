"""Train a byte-level BPE tokenizer from scratch on one text's corpus.

    python scripts/train_tokenizer.py bible

Uses the `tokenizers` library for the algorithm only: the vocabulary starts empty
(256 byte tokens) and every merge is learned from corpus.txt.
"""
import sys
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

# ponytail: hand-picked by corpus size (bible ~4M chars, torah and quran ~0.8M, gita ~0.1M); sweep once there are models to compare
VOCAB_SIZES = {"bible": 4096, "torah": 2048, "quran": 2048, "gita": 1024}
text = sys.argv[1]
VOCAB_SIZE = VOCAB_SIZES[text]
EOT = "<|endoftext|>"  # separates chapters during training

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed" / text
corpus = (DATA / "corpus.txt").read_text(encoding="utf-8")
chapters = corpus.split("\n\n")

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=VOCAB_SIZE,
    special_tokens=[EOT],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    show_progress=False,
)
tok.train_from_iterator(chapters, trainer=trainer)
tok.save(str(DATA / "tokenizer.json"))

# Round trip must be lossless on every chapter.
for ch in chapters:
    assert tok.decode(tok.encode(ch).ids) == ch, ch[:80]

n_tokens = sum(len(e.ids) for e in tok.encode_batch(chapters))
print(f"vocab {tok.get_vocab_size()}, {n_tokens:,} tokens, {len(corpus) / n_tokens:.2f} chars/token")
for s in ["In the beginning, God created the heavens and the earth.", "Blessed are the merciful, for they shall obtain mercy.", "Jehoshaphat", "And Jesus said to him, “Follow me.”"]:
    print(tok.encode(s).tokens)
