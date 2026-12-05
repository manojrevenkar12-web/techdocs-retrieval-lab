"""The retrieval systems compared in the lab, behind one interface: `search(question) -> [(doc index, score)]`."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import numpy as np

from ..corpus.extract import Doc
from .bm25 import BM25
from .dense import Dense
from .rerank import Reranker


@dataclass
class Result:
    ranked: list[int]
    scores: list[float]
    calls: int = 1
    trace: list[str] = field(default_factory=list)
    seconds: float = 0.0


def rrf(lists: list[list[int]], k: int = 60) -> list[int]:
    score: dict[int, float] = {}
    for lst in lists:
        for r, i in enumerate(lst):
            score[i] = score.get(i, 0.0) + 1.0 / (k + r + 1)
    return sorted(score, key=lambda i: -score[i])


class Single:
    def __init__(self, name: str, engine):
        self.name = name
        self.engine = engine

    def search(self, q: str, k: int = 10) -> Result:
        t = time.perf_counter()
        hits = self.engine.search(q, k)
        return Result([i for i, _ in hits], [s for _, s in hits], seconds=time.perf_counter() - t)


class Hybrid:
    def __init__(self, name: str, bm25: BM25, dense: Dense, depth: int = 50):
        self.name, self.bm25, self.dense, self.depth = name, bm25, dense, depth

    def search(self, q: str, k: int = 10) -> Result:
        t = time.perf_counter()
        fused = rrf([[i for i, _ in self.bm25.search(q, self.depth)], [i for i, _ in self.dense.search(q, self.depth)]])
        return Result(fused[:k], [1.0 / (r + 1) for r in range(min(k, len(fused)))], seconds=time.perf_counter() - t)


class Reranked:
    """Hybrid candidates, reordered by the cross-encoder with BM25 and dense scores as extra features."""

    def __init__(self, name: str, bm25: BM25, dense: Dense, reranker: Reranker, texts: list[str], depth: int = 30, blend: float = 1.0):
        self.name, self.bm25, self.dense, self.reranker, self.texts, self.depth = name, bm25, dense, reranker, texts, depth
        self.blend = blend  # weight of the hybrid rank next to the cross-encoder score (both standardised)

    def features(self, q: str, cands: list[int]) -> list[tuple[float, float]]:
        b = self.bm25.scores(q)[cands]
        d = self.dense.scores(q)[cands]
        b = b / (b.max() + 1e-6)
        return list(zip(b.tolist(), d.tolist(), strict=True))

    def search(self, q: str, k: int = 10) -> Result:
        t = time.perf_counter()
        cands = Hybrid("h", self.bm25, self.dense).search(q, self.depth).ranked
        s = self.reranker.score(q, [self.texts[i] for i in cands], self.features(q, cands))
        prior = 1.0 / (60.0 + np.arange(len(cands)))
        s = (s - s.mean()) / (s.std() + 1e-6) + self.blend * (prior - prior.mean()) / (prior.std() + 1e-6)
        order = np.argsort(-s)
        return Result([cands[i] for i in order[:k]], [float(s[i]) for i in order[:k]], seconds=time.perf_counter() - t)


PARAM = re.compile(r"`([A-Za-z_]\w*)`")
_OF_TICKED = re.compile(r"`(\w+)`(?: parameter| argument)? (?:of|in|to) (?:[\w-]+(?:'s)? )?`([A-Za-z_]\w*)`")
_OF_PLAIN = re.compile(r"`(\w+)`(?: parameter| argument)? (?:of|in|to) ([A-Za-z_]\w*)")
_TARGET_FIRST = re.compile(r"`(\w+)`: what does `(\w+)`")


def question_parts(question: str) -> tuple[str | None, str | None]:
    """(parameter, symbol) named in a question, read the way a person would read it."""
    if m := _TARGET_FIRST.search(question):
        return m.group(2), m.group(1)
    for pattern in (_OF_TICKED, _OF_PLAIN):
        if m := pattern.search(question):
            return m.group(1), m.group(2)
    names = PARAM.findall(question)
    return (names[0], None) if names else (None, None)


class Agent:
    """Agentic retrieval with three tools: search, follow "See Also" links, and keep documents that have a parameter.

    The policy is written in code (no language model): search; if the question names a parameter that no top document
    has, follow the links of the top documents; if that fails, search again with the parameter name as the query. A
    model-based planner can replace the policy; the tools and the budget stay the same.
    """

    def __init__(self, name: str, base, docs: list[Doc], max_calls: int = 3):
        self.name, self.base, self.docs, self.max_calls = name, base, docs, max_calls
        self.by_lib_name: dict[tuple[str, str], list[int]] = {}
        for i, d in enumerate(docs):
            self.by_lib_name.setdefault((d.lib, d.name), []).append(i)

    def _has(self, i: int, p: str) -> bool:
        return any(x.name == p for x in self.docs[i].params)

    def search(self, q: str, k: int = 10) -> Result:
        t = time.perf_counter()
        first = self.base.search(q, k)
        p, _ = question_parts(q)
        res = Result(list(first.ranked), list(first.scores), 1, ["search"])
        if p is None or any(self._has(i, p) for i in first.ranked[:3]):
            res.seconds = time.perf_counter() - t
            return res
        linked = []
        for i in first.ranked[:3]:
            d = self.docs[i]
            for n in d.see_also:
                linked += self.by_lib_name.get((d.lib, n), [])
        res.calls += 1
        res.trace.append("follow_links")
        hits = [i for i in dict.fromkeys(linked) if self._has(i, p)]
        if not hits and res.calls < self.max_calls:
            again = self.base.search(f"{p} {q}", k)
            res.calls += 1
            res.trace.append("search_by_parameter")
            hits = [i for i in again.ranked if self._has(i, p)]
        if hits:
            rest = [i for i in res.ranked if i not in hits]
            res.ranked = (hits + rest)[:k]
            res.scores = [1.0] * len(hits[:k]) + res.scores[: max(0, k - len(hits))]
        res.seconds = time.perf_counter() - t
        return res
