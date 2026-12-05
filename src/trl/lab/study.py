"""Runs every system on a benchmark, checks answers against the code, and checks the judges against the answers."""
from __future__ import annotations

import statistics
from collections import defaultdict

import numpy as np
from scipy.stats import kendalltau

from ..answer.reader import read
from ..bench.generate import VERIFIABLE, generate, is_eval_doc
from ..corpus.load import load_split
from ..judge import judges
from ..retrieve.systems import question_parts
from .build import acceptable, build

SYSTEMS = ["bm25", "dense_self", "dense_ft", "dense_ft_hn", "dense_adapted", "hybrid", "hybrid_rerank", "agent", "agent_unchecked"]
JUDGES = ["overlap", "agreement", "cross_encoder", "symbol_consistency"]


def benchmark(split: str, cfg: dict):
    if split == "dev":
        docs = [d for d in load_split("dev") if is_eval_doc(d.id)]
        return generate(docs, purpose="eval", per_tier=cfg["benchmark"]["dev_per_tier"], seed=cfg["seeds"]["dev"][0])
    return generate(load_split("held_out"), purpose="eval", per_tier=cfg["benchmark"]["held_out_per_tier"], seed=cfg["seeds"]["held_out"][0])


def _correct(q, ans, gold: set[int]) -> bool:
    if q.tier in ("default", "multi_hop"):
        return ans.text is not None and ans.text == q.answer
    if q.tier == "unanswerable":
        return ans.text is None
    return ans.cited is not None and ans.cited in gold


def run_seed(seed: int, split: str, cfg: dict, questions, built=None) -> dict:
    b = built or build(seed, split, cfg)
    ok = acceptable(b.docs)
    index = {d.id: i for i, d in enumerate(b.docs)}
    jc = cfg["judges"]
    reranked = b.systems["hybrid_rerank"]
    rows = []
    answers: dict[str, dict[str, object]] = defaultdict(dict)
    cache = {}
    for name in SYSTEMS:
        # "agent_unchecked" is the agent with a reader that does not check the named symbol (the ablation)
        key = "agent" if name == "agent_unchecked" else name
        sysm = b.systems[key]
        for q in questions:
            res = cache.get((key, q.id)) or sysm.search(q.text, 10)
            cache[(key, q.id)] = res
            gold = ok.get(q.gold, set()) if q.gold and q.gold in index else set()
            rank = next((r for r, i in enumerate(res.ranked) if i in gold), None)
            ans = read(q.text, res, b.docs, symbol_check=name != "agent_unchecked")
            answers[name][q.id] = ans
            rows.append({"system": name, "q": q.id, "tier": q.tier, "rank": rank, "correct": _correct(q, ans, gold),
                         "abstained": ans.text is None, "calls": res.calls, "ms": res.seconds * 1000})
    # judges, on the verifiable tiers only, where the truth is known
    jrows = []
    for name in SYSTEMS:
        other = "dense_adapted" if name == "bm25" else "bm25"
        for q in questions:
            if q.tier not in VERIFIABLE:
                continue
            ans = answers[name][q.id]
            _, target = question_parts(q.text)
            gold = ok.get(q.gold, set()) if q.gold and q.gold in index else set()
            verdicts = {
                "overlap": judges.overlap(q.text, ans, b.docs, b.bm25, target, jc["overlap_threshold"]),
                "agreement": judges.agreement(ans, answers[other][q.id]),
                "cross_encoder": judges.cross_encoder(q.text, ans, b.docs, b.texts, b.reranker, reranked.features,
                                                      jc["xenc_threshold"], b.bm25, target),
                "symbol_consistency": judges.symbol_consistency(q.text, ans, b.docs, b.bm25, target),
            }
            jrows.append({"system": name, "q": q.id, "tier": q.tier, "truth": _correct(q, ans, gold), **verdicts})
    return {"seed": seed, "rows": rows, "judges": jrows, "train_questions": b.train_questions, "adapt_questions": b.adapt_questions,
            "docs": len(b.docs)}


def _kappa(a: list[bool], b: list[bool]) -> float:
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return 0.0 if pe == 1 else (po - pe) / (1 - pe)


def summarize(runs: list[dict], questions) -> dict:
    tiers = sorted({q.tier for q in questions})
    out = {"systems": {}, "tiers": {t: sum(q.tier == t for q in questions) for t in tiers}}
    for name in SYSTEMS:
        per_seed = []
        for run in runs:
            rs = [r for r in run["rows"] if r["system"] == name]
            m = {}
            for t in tiers:
                tr = [r for r in rs if r["tier"] == t]
                if t != "unanswerable":
                    m[f"{t}_r1"] = float(np.mean([r["rank"] == 0 for r in tr]))
                    m[f"{t}_r5"] = float(np.mean([r["rank"] is not None and r["rank"] < 5 for r in tr]))
                    m[f"{t}_mrr"] = float(np.mean([0 if r["rank"] is None else 1 / (r["rank"] + 1) for r in tr]))
                m[f"{t}_acc"] = float(np.mean([r["correct"] for r in tr]))
            ver = [r for r in rs if r["tier"] in VERIFIABLE]
            ans = [r for r in rs if r["tier"] in ("named", "described", "default", "multi_hop")]
            m["verifiable_acc"] = float(np.mean([r["correct"] for r in ver]))
            m["wrong_answer_rate"] = float(np.mean([(not r["abstained"]) and not r["correct"] for r in ver]))
            m["answerable_recall5"] = float(np.mean([r["rank"] is not None and r["rank"] < 5 for r in ans]))
            m["answerable_r1"] = float(np.mean([r["rank"] == 0 for r in ans]))
            m["calls"] = float(np.mean([r["calls"] for r in rs]))
            ms = [r["ms"] for r in rs]
            m["p50_ms"] = float(np.percentile(ms, 50))
            m["p95_ms"] = float(np.percentile(ms, 95))
            per_seed.append(m)
        keys = per_seed[0].keys()
        out["systems"][name] = {k: round(statistics.mean(s[k] for s in per_seed), 4) for k in keys}
        out["systems"][name].update({f"{k}_sd": round(statistics.pstdev(s[k] for s in per_seed), 4)
                                     for k in ("verifiable_acc", "answerable_recall5", "described_r1", "multi_hop_acc") if k in keys})
    # judges against truth
    jr = [j for run in runs for j in run["judges"]]
    out["judges"] = {}
    for jname in JUDGES:
        truth = [j["truth"] for j in jr]
        verdict = [j[jname] for j in jr]
        tp = sum(t and v for t, v in zip(truth, verdict, strict=True))
        prec = tp / max(1, sum(verdict))
        rec = tp / max(1, sum(truth))
        est = {s: float(np.mean([j[jname] for j in jr if j["system"] == s])) for s in SYSTEMS}
        true = {s: float(np.mean([j["truth"] for j in jr if j["system"] == s])) for s in SYSTEMS}
        tau = kendalltau([est[s] for s in SYSTEMS], [true[s] for s in SYSTEMS]).statistic
        out["judges"][jname] = {"precision": round(prec, 4), "recall": round(rec, 4), "kappa": round(_kappa(truth, verdict), 4),
                                "tau_vs_truth": round(float(tau), 4), "estimated": {k: round(v, 4) for k, v in est.items()},
                                "true": {k: round(v, 4) for k, v in true.items()},
                                "inflation": {k: round(est[k] - true[k], 4) for k in SYSTEMS}}
    # does the label-free (silver, provenance) retrieval metric rank systems the way verified accuracy does?
    silver = [out["systems"][s]["answerable_r1"] for s in SYSTEMS]
    verified = [out["systems"][s]["verifiable_acc"] for s in SYSTEMS]
    out["silver_vs_verified_tau"] = round(float(kendalltau(silver, verified).statistic), 4)
    out["train_questions"] = runs[0]["train_questions"]
    out["adapt_questions"] = runs[0]["adapt_questions"]
    out["docs"] = runs[0]["docs"]
    out["questions"] = len(questions)
    out["seeds"] = [r["seed"] for r in runs]
    return out


def study(split: str, cfg: dict) -> dict:
    questions = benchmark(split, cfg)
    runs = [run_seed(s, split, cfg, questions) for s in cfg["seeds"]["dev" if split == "dev" else "held_out"]]
    result = summarize(runs, questions)
    result["examples"] = examples(runs[0], questions)
    return result


def examples(run: dict, questions, n: int = 4) -> list[dict]:
    """A few questions per tier with each system's outcome, for the console."""
    by_q = defaultdict(dict)
    for r in run["rows"]:
        by_q[r["q"]][r["system"]] = {"rank": r["rank"], "correct": r["correct"], "abstained": r["abstained"]}
    out = []
    for tier in sorted({q.tier for q in questions}):
        for q in [x for x in questions if x.tier == tier][:n]:
            out.append({"id": q.id, "tier": tier, "lib": q.lib, "text": q.text, "answer": q.answer, "gold": q.gold, "systems": by_q[q.id]})
    return out
