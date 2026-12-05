"""Lexical search: BM25 over a sparse inverted index."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from .tokens import content_words


class BM25:
    name = "bm25"

    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(texts)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths = np.zeros(self.n, dtype=np.float32)
        for i, t in enumerate(texts):
            tf = Counter(content_words(t))
            self.lengths[i] = sum(tf.values())
            for w, c in tf.items():
                self.postings[w].append((i, c))
        self.avg = float(self.lengths.mean()) if self.n else 1.0
        self.idf = {w: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self.postings.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        for w in set(content_words(query)):
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i, c in self.postings[w]:
                s[i] += idf * c * (self.k1 + 1) / (c + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg))
        return s

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(query)
        top = np.argpartition(-s, min(k, self.n - 1))[:k]
        return sorted(((int(i), float(s[i])) for i in top), key=lambda x: -x[1])
