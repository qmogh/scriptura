"""Train a byte-level BPE tokenizer from scratch on the Bible corpus.

Uses the `tokenizers` library for the algorithm only: the vocabulary starts empty
(256 byte tokens) and every merge is learned from corpus.txt.
"""
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

VOCAB_SIZE = 4096  # ponytail: picked for a ~4M-char corpus; sweep 2k-8k once there's a model to compare
EOT = "<|endoftext|>"  # separates chapters during training

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/bible"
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
