"""Dense retrieval: a bi-encoder over hashed words and character trigrams, trained from scratch in PyTorch.

No pretrained weights are used (the workspace that built this cannot reach a model hub), so the encoder starts from
nothing: self-supervised pairs from the docs themselves, then synthetic questions, then mined hard negatives.
"""
from __future__ import annotations

import random
import re

import numpy as np
import torch
from torch import nn

from .tokens import hashed

BUCKETS = 2 ** 17


_CACHE: dict[tuple[str, int], list[int]] = {}


def _ids(text: str, max_len: int) -> list[int]:
    key = (text, max_len)
    hit = _CACHE.get(key)
    if hit is None:
        if len(_CACHE) > 400_000:
            _CACHE.clear()
        hit = _CACHE[key] = hashed(text, BUCKETS, max_len)
    return hit


def _batch(texts: list[str], max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    ids, offsets = [], []
    for t in texts:
        offsets.append(len(ids))
        ids.extend(_ids(t, max_len))
    return torch.tensor(ids, dtype=torch.long), torch.tensor(offsets, dtype=torch.long)


class BiEncoder(nn.Module):
    def __init__(self, dim: int = 192):
        super().__init__()
        self.emb = nn.EmbeddingBag(BUCKETS, dim, mode="mean", sparse=True)
        nn.init.normal_(self.emb.weight, std=0.05)
        self.q_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.d_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def encode(self, texts: list[str], side: str, max_len: int) -> torch.Tensor:
        ids, off = _batch(texts, max_len)
        base = self.emb(ids, off)
        head = self.q_head if side == "q" else self.d_head
        return nn.functional.normalize(base + head(base), dim=-1)


class Dense:
    """A trained bi-encoder plus the document matrix of the corpus it searches."""

    def __init__(self, name: str, model: BiEncoder):
        self.name = name
        self.model = model
        self.matrix: np.ndarray | None = None

    def index(self, texts: list[str]) -> Dense:
        self.model.eval()
        with torch.no_grad():
            parts = [self.model.encode(texts[i: i + 256], "d", 200).numpy() for i in range(0, len(texts), 256)]
        self.matrix = np.concatenate(parts)
        return self

    def query_vectors(self, queries: list[str]) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            return self.model.encode(queries, "q", 64).numpy()

    def scores(self, query: str) -> np.ndarray:
        return self.matrix @ self.query_vectors([query])[0]

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(query)
        top = np.argpartition(-s, min(k, len(s) - 1))[:k]
        return sorted(((int(i), float(s[i])) for i in top), key=lambda x: -x[1])


def self_supervised_pairs(docs, rng: random.Random) -> list[tuple[str, int]]:
    """Pairs that need no questions at all: summary line -> doc, parameter description -> doc, a later sentence -> doc."""
    pairs = []
    for i, d in enumerate(docs):
        pairs.append((d.summary, i))
        for p in d.params:
            if p.desc and len(p.desc) > 25:
                pairs.append((f"{p.name} {p.desc[:200]}", i))
        sents = [s for s in re.split(r"(?<=[.!?])\s+", d.text.replace("\n", " ")) if 40 < len(s) < 240]
        if len(sents) > 1:
            pairs.append((rng.choice(sents[1:]), i))
    return pairs


def train(model: BiEncoder, pairs: list[tuple[str, int]], doc_texts: list[str], *, epochs: int, seed: int,
          hard: dict[int, list[int]] | None = None, batch: int = 128, lr: float = 2e-3, temperature: float = 0.05) -> BiEncoder:
    """InfoNCE with in-batch negatives; with `hard`, one mined hard negative per pair joins the denominator."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    sparse = torch.optim.SparseAdam(list(model.emb.parameters()), lr=lr)
    dense = torch.optim.Adam([p for n, p in model.named_parameters() if not n.startswith("emb.")], lr=lr)
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(pairs), generator=g).tolist()
        for s in range(0, len(order), batch):
            chunk = [pairs[i] for i in order[s: s + batch]]
            if len(chunk) < 4:
                continue
            q = model.encode([c[0] for c in chunk], "q", 64)
            docs = [c[1] for c in chunk]
            negs = []
            if hard:
                for qi in range(len(chunk)):
                    cand = [h for h in hard.get(order[s + qi], []) if h not in docs]
                    if cand:
                        negs.append(rng.choice(cand[:5]))
            d = model.encode([doc_texts[i] for i in docs + negs], "d", 200)
            logits = q @ d.T / temperature
            same = torch.tensor([[a == b for b in docs + negs] for a in docs])
            target = torch.arange(len(chunk))
            logits = logits.masked_fill(same & ~torch.eye(len(chunk), len(docs) + len(negs), dtype=torch.bool), -1e4)
            loss = nn.functional.cross_entropy(logits, target)
            sparse.zero_grad()
            dense.zero_grad()
            loss.backward()
            sparse.step()
            dense.step()
    model.eval()
    return model
