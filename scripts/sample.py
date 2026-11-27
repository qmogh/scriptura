"""Generate text from a trained run.

    python scripts/sample.py runs/bible "The LORD is my shepherd"

With no prompt, the model starts a fresh chapter.
"""
import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import GPT

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("prompt", nargs="?", default="")
ap.add_argument("-n", "--tokens", type=int, default=300)
ap.add_argument("-t", "--temperature", type=float, default=0.8)
ap.add_argument("-k", "--top-k", type=int, default=50)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

torch.manual_seed(args.seed)
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load(ROOT / args.run / "ckpt.pt", map_location=device)
cfg = ckpt["cfg"]
tok = Tokenizer.from_file(str(ROOT / "data/processed" / cfg["text"] / "tokenizer.json"))
eot = tok.token_to_id("<|endoftext|>")

model = GPT(cfg, tok.get_vocab_size()).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

start = tok.encode(args.prompt).ids if args.prompt else [eot]
idx = model.generate(torch.tensor([start], device=device), args.tokens, args.temperature, args.top_k, stop=eot)
print(tok.decode(idx[0].tolist()))
