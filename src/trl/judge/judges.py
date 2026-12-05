"""Reference-free judges: they score an answer without knowing the right one.

Each judge sees the question, the answer (or the abstention) and the documents, never the gold label. The lab then
checks every judge against the questions whose answers can be verified from the code, which is how you learn how far
to trust a judge before using it on questions nobody can check.
"""
from __future__ import annotations

from ..answer.reader import Answer
from ..corpus.extract import Doc
from ..retrieve.bm25 import BM25
from ..retrieve.tokens import content_words

LIB_WORDS = {"numpy", "scipy", "networkx", "python", "requests", "pandas", "scikit", "learn", "sklearn", "sqlalchemy"}


def _probe_absent(question_target: str | None, param: str, bm25: BM25, docs: list[Doc]) -> bool:
    """For an abstention: search for the symbol and parameter; the abstention looks right if no hit has the parameter."""
    hits = bm25.search(f"{question_target or ''} {param}", 10)
    return not any(p.name == param for i, _ in hits for p in docs[i].params)


def overlap(question: str, ans: Answer, docs: list[Doc], bm25: BM25, target: str | None, threshold: float) -> bool:
    """Grounding judge: the cited document contains the parameter asked about and most of the question's words."""
    if ans.cited is None:
        return ans.param is not None and _probe_absent(target, ans.param, bm25, docs)
    d = docs[ans.cited]
    if ans.param and not any(p.name == ans.param for p in d.params):
        return False
    q = [w for w in content_words(question) if w not in LIB_WORDS and w != (ans.param or "").lower()]
    if not q:
        return True
    have = set(content_words(f"{d.qualname} {d.signature} {d.text}"))
    return sum(w in have for w in q) / len(q) >= threshold


def agreement(ans: Answer, other: Answer) -> bool:
    """Consistency judge: a second, independent system reaches the same answer (or also abstains)."""
    if ans.cited is None or other.cited is None:
        return ans.cited is None and other.cited is None
    return ans.text == other.text


def cross_encoder(question: str, ans: Answer, docs: list[Doc], texts: list[str], reranker, features, threshold: float,
                  bm25: BM25, target: str | None) -> bool:
    """Model judge: the trained cross-encoder thinks the cited document answers the question."""
    if ans.cited is None:
        return ans.param is not None and _probe_absent(target, ans.param, bm25, docs)
    s = reranker.score(question, [texts[ans.cited]], features(question, [ans.cited]))[0]
    return bool(s > threshold)


def symbol_consistency(question: str, ans: Answer, docs: list[Doc], bm25: BM25, target: str | None) -> bool:
    """Structural judge: an answer must come from the symbol the question names and that symbol must have the
    parameter; an abstention must be about a symbol that exists and lacks it. Needs no model and no label."""
    if target is None:
        return overlap(question, ans, docs, bm25, target, 0.5)
    hits = [i for i, _ in bm25.search(target, 20) if docs[i].name.lower() == target.lower()]
    if ans.cited is None:
        return bool(hits) and ans.param is not None and not any(p.name == ans.param for i in hits for p in docs[i].params)
    d = docs[ans.cited]
    return d.name.lower() == target.lower() and (ans.param is None or any(p.name == ans.param for p in d.params))

