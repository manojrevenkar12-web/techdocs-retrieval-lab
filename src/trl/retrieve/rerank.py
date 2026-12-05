"""Reranking: a small cross-encoder (transformer over the question and document together), trained from scratch.

Each document token also carries a flag saying whether it appears in the question, which a small model trained on a
few thousand synthetic questions needs in order to learn matching rather than memorise topics.
"""
from __future__ import annotations

import random
import zlib

import numpy as np
import torch
from torch import nn

from .tokens import content_words

VOCAB = 2 ** 15
Q_LEN, D_LEN = 32, 128


def _ids(words: list[str]) -> list[int]:
    return [2 + zlib.crc32(w.encode()) % (VOCAB - 2) for w in words]


def encode_pair(query: str, doc: str) -> tuple[list[int], list[int]]:
    q = content_words(query)[:Q_LEN]
    d = content_words(doc)[:D_LEN]
    qs = set(q)
    ids = [1] + _ids(q) + [1] + _ids(d)
    flags = [0] * (len(q) + 2) + [1 + (w in qs) for w in d]
    return ids, flags


class CrossEncoder(nn.Module):
    def __init__(self, dim: int = 96, layers: int = 2, heads: int = 4):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, dim, padding_idx=0)
        self.flag = nn.Embedding(3, dim)
        self.pos = nn.Embedding(Q_LEN + D_LEN + 2, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(dim + 2, dim), nn.GELU(), nn.Linear(dim, 1))

    def forward(self, ids, flags, feats):
        pos = torch.arange(ids.shape[1]).unsqueeze(0)
        x = self.tok(ids) + self.flag(flags) + self.pos(pos)
        h = self.enc(x, src_key_padding_mask=ids == 0)
        return self.head(torch.cat([h[:, 0], feats], dim=-1)).squeeze(-1)


def _tensors(pairs, feats):
    n = max(len(p[0]) for p in pairs)
    ids = torch.zeros(len(pairs), n, dtype=torch.long)
    flags = torch.zeros(len(pairs), n, dtype=torch.long)
    for i, (a, b) in enumerate(pairs):
        ids[i, : len(a)] = torch.tensor(a)
        flags[i, : len(b)] = torch.tensor(b)
    return ids, flags, torch.tensor(feats, dtype=torch.float32)


class Reranker:
    name = "rerank"

    def __init__(self, model: CrossEncoder):
        self.model = model

    def score(self, query: str, docs: list[str], feats: list[tuple[float, float]]) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            return self.model(*_tensors([encode_pair(query, d) for d in docs], feats)).numpy()


def train(examples: list[tuple[str, list[str], list[tuple[float, float]]]], *, epochs: int, seed: int, lr: float = 1e-3) -> Reranker:
    """`examples`: (question, [positive, negatives...], features per doc). Listwise softmax, positive first."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = CrossEncoder()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    for _ in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for s in range(0, len(order), 16):
            group = [examples[i] for i in order[s: s + 16]]
            pairs, feats, sizes = [], [], []
            for q, docs, f in group:
                pairs += [encode_pair(q, d) for d in docs]
                feats += f
                sizes.append(len(docs))
            scores = model(*_tensors(pairs, feats))
            loss, at = 0.0, 0
            for n in sizes:
                loss = loss + nn.functional.cross_entropy(scores[at: at + n].unsqueeze(0), torch.tensor([0]))
                at += n
            opt.zero_grad()
            (loss / len(sizes)).backward()
            opt.step()
    model.eval()
    return Reranker(model)
