"""Train a GPT from scratch on one text.

    python scripts/train.py configs/bible.json [key=value ...]

Overrides are applied on top of the config and saved with the run.
"""
import json
import math
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import GPT

ROOT = Path(__file__).resolve().parent.parent
cfg = json.loads(Path(sys.argv[1]).read_text())
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    assert k in cfg, f"unknown config key {k}"
    cfg[k] = type(cfg[k])(v)

torch.manual_seed(cfg["seed"])
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
out = ROOT / cfg["out_dir"]
out.mkdir(parents=True, exist_ok=True)
(out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
log = open(out / "log.txt", "w")


def say(msg):
    print(msg, flush=True)
    log.write(msg + "\n")
    log.flush()


# Data: every 20th chapter is held out for validation. Chapters end with <|endoftext|>.
data_dir = ROOT / "data/processed" / cfg["text"]
tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
eot = tok.token_to_id("<|endoftext|>")
chapters = (data_dir / "corpus.txt").read_text(encoding="utf-8").split("\n\n")
ids = {"train": [], "val": []}
for i, enc in enumerate(tok.encode_batch(chapters)):
    ids["val" if i % 20 == 0 else "train"] += enc.ids + [eot]
data = {k: torch.tensor(v) for k, v in ids.items()}

B, T = cfg["batch_size"], cfg["block_size"]


def get_batch(split):
    d = data[split]
    ix = torch.randint(len(d) - T - 1, (B,))
    x = torch.stack([d[i:i + T] for i in ix])
    y = torch.stack([d[i + 1:i + T + 1] for i in ix])
    return x.to(device), y.to(device)


model = GPT(cfg, tok.get_vocab_size()).to(device)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(
    [{"params": [p for p in params if p.dim() >= 2], "weight_decay": cfg["weight_decay"]},
     {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
    lr=cfg["lr"], betas=(0.9, 0.95),
)
say(f"device {device} | {sum(p.numel() for p in params) / 1e6:.1f}M params | "
    f"train {len(data['train']):,} tokens | val {len(data['val']):,} tokens")


def lr_at(it):
    if it < cfg["warmup_iters"]:
        return cfg["lr"] * (it + 1) / cfg["warmup_iters"]
    progress = (it - cfg["warmup_iters"]) / max(1, cfg["max_iters"] - cfg["warmup_iters"])
    return cfg["min_lr"] + 0.5 * (1 + math.cos(math.pi * progress)) * (cfg["lr"] - cfg["min_lr"])


@torch.no_grad()
def evaluate():
    model.eval()
    losses = {s: torch.stack([model(*get_batch(s))[1] for _ in range(cfg["eval_iters"])]).mean().item() for s in data}
    model.train()
    return losses


best, t0 = float("inf"), time.time()
for it in range(cfg["max_iters"] + 1):
    if it % cfg["eval_interval"] == 0:
        losses = evaluate()
        saved = losses["val"] < best
        if saved:
            best = losses["val"]
            torch.save({"model": model.state_dict(), "cfg": cfg, "iter": it, "val_loss": best}, out / "ckpt.pt")
        say(f"iter {it:5d} | train {losses['train']:.3f} | val {losses['val']:.3f} | "
            f"{time.time() - t0:6.0f}s{' | saved' if saved else ''}")
    if it == cfg["max_iters"]:
        break
    for g in opt.param_groups:
        g["lr"] = lr_at(it)
    _, loss = model(*get_batch("train"))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

say(f"best val {best:.3f} -> {out / 'ckpt.pt'}")
