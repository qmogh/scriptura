"""A small GPT: token + position embeddings, pre-norm transformer blocks, tied output head."""
from pathlib import Path

import torch
import torch.nn as nn
from tokenizers import Tokenizer
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, self.n_head, self.dropout = cfg["n_embd"], cfg["n_head"], cfg["dropout"]
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.resid_drop = nn.Dropout(self.dropout)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(self.dropout))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in self.qkv(self.ln1(x)).split(C, dim=2))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.resid_drop(self.proj(y.transpose(1, 2).reshape(B, T, C)))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, cfg, vocab_size):
        super().__init__()
        d, self.block_size = cfg["n_embd"], cfg["block_size"]
        self.tok = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(self.block_size, d)
        self.drop = nn.Dropout(cfg["dropout"])
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg["n_layer"])])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        x = self.drop(self.tok(idx) + self.pos(torch.arange(idx.size(1), device=idx.device)))
        logits = self.head(self.ln_f(self.blocks(x)))
        loss = None if targets is None else F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, n, temperature=1.0, top_k=None, stop=None):
        for _ in range(n):
            logits = self(idx[:, -self.block_size:])[0][:, -1] / temperature
            if top_k:
                logits[logits < torch.topk(logits, top_k).values[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            if nxt.item() == stop:
                break
            idx = torch.cat([idx, nxt], dim=1)
        return idx


def load_run(run):
    """Load a trained run (e.g. "runs/bible") and its tokenizer."""
    ckpt = torch.load(ROOT / run / "ckpt.pt", map_location=DEVICE)
    tok = Tokenizer.from_file(str(ROOT / "data/processed" / ckpt["cfg"]["text"] / "tokenizer.json"))
    model = GPT(ckpt["cfg"], tok.get_vocab_size()).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    return model.eval(), tok


def complete(model, tok, prompt, n=300, temperature=0.8, top_k=50):
    """Return the model's continuation of prompt (without the prompt). An empty prompt starts a new chapter."""
    eot = tok.token_to_id("<|endoftext|>")
    start = tok.encode(prompt).ids if prompt else [eot]
    idx = model.generate(torch.tensor([start], device=DEVICE), n, temperature, top_k, stop=eot)
    return tok.decode(idx[0, len(start):].tolist())
