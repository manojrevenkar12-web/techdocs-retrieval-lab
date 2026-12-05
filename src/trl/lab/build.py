"""Trains every model for one seed and builds the systems over one target corpus.

Models only ever learn from dev libraries, except the label-free adaptation step, which uses nothing but the target
corpus's own documents (self-supervised pairs and synthetic questions written with the training templates), exactly
what is available on the day a new customer connects their docs.
"""
from __future__ import annotations

import random
import sys
import time
from dataclasses import dataclass

from ..bench.generate import generate, is_eval_doc
from ..corpus.extract import Doc
from ..corpus.load import doc_text, load_split
from ..retrieve import dense as dense_mod
from ..retrieve import rerank as rerank_mod
from ..retrieve.bm25 import BM25
from ..retrieve.dense import BiEncoder, Dense
from ..retrieve.systems import Agent, Hybrid, Reranked, Single


def acceptable(docs: list[Doc]) -> dict[str, set[int]]:
    """Documents that answer a question written from a given document: same library and same name."""
    by = {}
    for i, d in enumerate(docs):
        by.setdefault((d.lib, d.name), set()).add(i)
    return {d.id: by[(d.lib, d.name)] for d in docs}


@dataclass
class Built:
    docs: list[Doc]
    texts: list[str]
    systems: dict
    bm25: BM25
    reranker: object
    train_questions: int
    adapt_questions: int


def _question_pairs(questions, docs: list[Doc]) -> list[tuple[str, int]]:
    index = {d.id: i for i, d in enumerate(docs)}
    return [(q.text, index[q.gold]) for q in questions if q.gold in index]


def _mine(engine, pairs, ok: dict[int, set[int]], depth: int = 20) -> dict[int, list[int]]:
    hard = {}
    for n, (q, i) in enumerate(pairs):
        hard[n] = [j for j, _ in engine.search(q, depth) if j not in ok.get(i, {i})][:8]
    return hard


def _log(t0: float, msg: str) -> None:
    print(f"  [{time.time() - t0:6.0f}s] {msg}", file=sys.stderr, flush=True)


def build(seed: int, target_split: str, cfg: dict) -> Built:
    t0 = time.time()
    rng = random.Random(seed)
    dev_docs = load_split("dev")
    train_docs = [d for d in dev_docs if not is_eval_doc(d.id)]
    dev_texts = [doc_text(d) for d in dev_docs]
    dev_ok = {i: acceptable(dev_docs)[d.id] for i, d in enumerate(dev_docs)}
    t = cfg["training"]

    # 1. self-supervised: pairs from the dev docs themselves
    self_pairs = dense_mod.self_supervised_pairs(dev_docs, rng)
    m_self = dense_mod.train(BiEncoder(), self_pairs, dev_texts, epochs=t["self_epochs"], seed=seed)
    _log(t0, "self-supervised encoder")
    snap_self = BiEncoder()
    snap_self.load_state_dict(m_self.state_dict())

    # 2. synthetic questions from dev training documents (training templates only)
    train_q = []
    for r in range(t["question_rounds"]):
        train_q += generate(train_docs, purpose="train", per_tier=10 ** 6, seed=seed * 100 + r)
    q_pairs = _question_pairs(train_q, dev_docs)
    m_ft = dense_mod.train(m_self, q_pairs + self_pairs, dev_texts, epochs=t["ft_epochs"], seed=seed + 1)
    _log(t0, "fine-tuned on synthetic questions")
    snap_ft = BiEncoder()
    snap_ft.load_state_dict(m_ft.state_dict())

    # 3. hard negatives mined with BM25 and the current model
    dev_bm25 = BM25(dev_texts)
    cur = Dense("tmp", m_ft).index(dev_texts)
    hn_bm = _mine(dev_bm25, q_pairs, dev_ok)
    hn_de = _mine(cur, q_pairs, dev_ok)
    hard = {n: list(dict.fromkeys(hn_de[n][:4] + hn_bm[n][:4])) for n in hn_bm}
    m_hn = dense_mod.train(m_ft, q_pairs, dev_texts, epochs=t["hn_epochs"], seed=seed + 2, hard=hard)
    _log(t0, "hard negatives")
    snap_hn = BiEncoder()
    snap_hn.load_state_dict(m_hn.state_dict())

    # target corpus
    docs = load_split(target_split)
    texts = [doc_text(d) for d in docs]
    bm25 = BM25(texts)

    # 4. label-free adaptation to the target corpus
    adapt_q = generate(docs, purpose="train", per_tier=10 ** 6, seed=seed * 100 + 77)
    adapt_pairs = _question_pairs(adapt_q, docs) + dense_mod.self_supervised_pairs(docs, rng)
    m_ad = dense_mod.train(m_hn, adapt_pairs, texts, epochs=t["adapt_epochs"], seed=seed + 3, lr=t["adapt_lr"])

    _log(t0, "adapted to target corpus")
    dense_self = Dense("dense_self", snap_self).index(texts)
    dense_ft = Dense("dense_ft", snap_ft).index(texts)
    dense_hn = Dense("dense_ft_hn", snap_hn).index(texts)
    dense_ad = Dense("dense_adapted", m_ad).index(texts)

    # 5. cross-encoder trained on dev synthetic questions, negatives from the dev hybrid
    dev_dense = Dense("dev", snap_hn).index(dev_texts)
    dev_hybrid = Hybrid("h", dev_bm25, dev_dense)
    feat_sys = Reranked("f", dev_bm25, dev_dense, None, dev_texts)
    examples = []
    for q, i in rng.sample(q_pairs, min(len(q_pairs), t["rerank_examples"])):
        cands = [j for j in dev_hybrid.search(q, 20).ranked if j not in dev_ok.get(i, {i})][: t["rerank_negatives"]]
        ids = [i] + cands
        examples.append((q, [dev_texts[j] for j in ids], feat_sys.features(q, ids)))
    reranker = rerank_mod.train(examples, epochs=t["rerank_epochs"], seed=seed + 4)

    _log(t0, "cross-encoder")
    hybrid = Hybrid("hybrid", bm25, dense_ad)
    reranked = Reranked("hybrid_rerank", bm25, dense_ad, reranker, texts, blend=cfg["retrieval"]["rerank_blend"])
    systems = {
        "bm25": Single("bm25", bm25),
        "dense_self": Single("dense_self", dense_self),
        "dense_ft": Single("dense_ft", dense_ft),
        "dense_ft_hn": Single("dense_ft_hn", dense_hn),
        "dense_adapted": Single("dense_adapted", dense_ad),
        "hybrid": hybrid,
        "hybrid_rerank": reranked,
        "agent": Agent("agent", reranked, docs),
    }
    return Built(docs, texts, systems, bm25, reranker, len(q_pairs), len(adapt_q))
