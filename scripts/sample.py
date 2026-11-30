"""Generate text from a trained run.

    python scripts/sample.py runs/bible "The LORD is my shepherd"

With no prompt, the model starts a fresh chapter.
"""
import argparse

import torch

from model import complete, load_run

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("prompt", nargs="?", default="")
ap.add_argument("-n", "--tokens", type=int, default=300)
ap.add_argument("-t", "--temperature", type=float, default=0.8)
ap.add_argument("-k", "--top-k", type=int, default=50)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

torch.manual_seed(args.seed)
model, tok = load_run(args.run)
print(args.prompt + complete(model, tok, args.prompt, args.tokens, args.temperature, args.top_k))
