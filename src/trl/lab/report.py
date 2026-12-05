"""Writes README.md from docs/README.template.md and the console's data. Never edit those two files by hand."""
from __future__ import annotations

import json
import re

import yaml

from ..corpus.extract import LIBRARIES
from ..corpus.load import load
from ..paths import CONFIG, REPORTS, ROOT
from .contract import evaluate

LABEL = {"bm25": "BM25", "dense_self": "Dense, self-supervised only", "dense_ft": "Dense, + synthetic questions",
         "dense_ft_hn": "Dense, + hard negatives", "dense_adapted": "Dense, + label-free adaptation", "hybrid": "Hybrid (BM25 + dense, RRF)",
         "hybrid_rerank": "Hybrid + cross-encoder", "agent": "**Agent** (links, parameter search) + checked reader",
         "agent_unchecked": "Agent, reader without the symbol check"}
JUDGE = {"overlap": "Word overlap with the cited doc", "agreement": "Two systems agree", "cross_encoder": "Cross-encoder (a model judging)",
         "symbol_consistency": "Symbol and parameter check"}
TIERS = [("named", "Names the function"), ("default", "Default value"), ("described", "Describes it, no name"),
         ("multi_hop", "Two hops via See Also"), ("unanswerable", "No answer exists")]


def _load(name: str):
    p = REPORTS / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pct(v: float | None, d: int = 1) -> str:
    return "–" if v is None else f"{100 * v:.{d}f}%"


def _table(head: list[str], rows: list[list[str]], align: str | None = None) -> str:
    align = align or "|---|" + "---:|" * (len(head) - 1)
    return "\n".join(["| " + " | ".join(head) + " |", align] + ["| " + " | ".join(r) + " |" for r in rows])


def headline(s: dict) -> str:
    names = ["bm25", "hybrid_rerank", "agent_unchecked", "agent"]
    head = ["", "BM25", "Hybrid + cross-encoder", "Agent, unchecked reader", "**Agent, checked reader**"]
    m = s["systems"]
    rows = [
        ["Verified accuracy (answer checked against the code)", *[pct(m[n]["verifiable_acc"]) for n in names]],
        ["Wrong answers (answered and wrong)", *[pct(m[n]["wrong_answer_rate"]) for n in names]],
        ["Right abstentions on questions with no answer", *[pct(m[n]["unanswerable_acc"]) for n in names]],
        ["Two-hop questions answered", *[pct(m[n]["multi_hop_acc"]) for n in names]],
        ["Right doc first, question describes but never names it", *[pct(m[n]["described_r1"]) for n in names]],
        ["Retrieval time, 95th percentile (2 CPU cores)", *[f"{m[n]['p95_ms']:.0f} ms" for n in names]],
    ]
    rows = [[r[0], *r[1:-1], f"**{r[-1]}**"] for r in rows]
    return _table(head, rows)


def systems_table(s: dict) -> str:
    rows = []
    for n, lab in LABEL.items():
        m = s["systems"][n]
        sd = m.get("verifiable_acc_sd")
        rows.append([lab, pct(m["verifiable_acc"]) + (f" ± {100 * sd:.1f}" if sd is not None else ""), pct(m["wrong_answer_rate"]),
                     pct(m["answerable_r1"]), pct(m["answerable_recall5"]), f"{m['calls']:.2f}", f"{m['p50_ms']:.1f}", f"{m['p95_ms']:.0f}"])
    return _table(["System", "Verified accuracy (± sd over seeds)", "Wrong answers", "Right doc first", "Right doc in top 5",
                   "Retrieval calls", "p50 ms", "p95 ms"], rows)


def tier_table(s: dict) -> str:
    rows = []
    for n, lab in LABEL.items():
        m = s["systems"][n]
        cells = []
        for t, _ in TIERS:
            if t == "unanswerable":
                cells.append(pct(m["unanswerable_acc"]) + " abstained")
            elif t in ("default", "multi_hop"):
                cells.append(f"{pct(m[f'{t}_r1'])} / {pct(m[f'{t}_acc'])}")
            else:
                cells.append(pct(m[f"{t}_r1"]))
        rows.append([lab, *cells])
    head = ["System", *[f"{lab} ({s['tiers'].get(t, 0)})" for t, lab in TIERS]]
    return _table(head, rows) + "\n\nCells: right document first; for default-value and two-hop questions, right document first / answer right."


def judges_table(s: dict) -> str:
    rows = [[JUDGE[j], pct(v["precision"]), pct(v["recall"]), f"{v['kappa']:.2f}", f"{v['tau_vs_truth']:.2f}",
             f"{100 * max(v['inflation'].values()):+.1f} / {100 * min(v['inflation'].values()):+.1f} pts"] for j, v in s["judges"].items()]
    return _table(["Judge (never sees the answer)", "Precision", "Recall", "Agreement with truth (κ)", "Ranks systems like the truth (τ)",
                   "Most over / under-estimated system"], rows)


def corpus_table() -> str:
    rows = []
    for lib, spec in LIBRARIES.items():
        mods = ", ".join(m.split(".")[-1] for m in spec["modules"][:6]) + ("…" if len(spec["modules"]) > 6 else "")
        rows.append([lib, spec["split"].replace("_", "-"), str(len(load(lib))), mods])
    return _table(["Library", "Role", "Documents", "Modules"], rows, "|---|---|---:|---|")


def dev_vs_heldout(dev: dict, held: dict) -> str:
    keys = [("verifiable_acc", "Verified accuracy"), ("wrong_answer_rate", "Wrong answers"), ("described_r1", "Described, right doc first"),
            ("multi_hop_acc", "Two-hop answered")]
    rows = [[LABEL[n].replace("**", ""), lab, pct(dev["systems"][n][k]), pct(held["systems"][n][k])]
            for n in ("bm25", "hybrid_rerank", "agent") for k, lab in keys]
    return _table(["System", "Measure", "Dev libraries", "Held-out libraries"], rows, "|---|---|---:|---:|")


def claims_md(claims: list[dict]) -> str:
    def f(v):
        return "–" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
    return _table(["", "Claim", "Measured", "Against"],
                  [["✅" if c["passed"] else "❌", c["claim"], f(c["value"]), f(c["against"])] for c in claims], "|---|---|---:|---:|")


def build() -> str:
    dev = _load("dev")
    if dev is None:
        raise SystemExit("run `trl dev` first")
    held = _load("heldout")
    primary = held or dev
    claims = evaluate(primary, yaml.safe_load((CONFIG / "evals.yml").read_text(encoding="utf-8")))
    data = {"primary": "held-out" if held else "dev", "dev": dev, "heldout": held, "claims": claims}
    out = ROOT / "web" / "public" / "data"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    m = primary["systems"]
    jd = primary["judges"]
    vars_ = {
        "primary": ("held-out libraries (pandas, scikit-learn, SQLAlchemy), never seen in training or tuning" if held
                    else "dev libraries (held-out not run yet)"),
        "headline": headline(primary), "systems_table": systems_table(primary), "tier_table": tier_table(primary),
        "judges_table": judges_table(primary), "corpus_table": corpus_table(), "claims": claims_md(claims),
        "claims_held": f"{sum(c['passed'] for c in claims)} of {len(claims)}",
        "dev_vs_heldout": dev_vs_heldout(dev, held) if held else "_Held-out libraries have not been run._",
        "questions": f"{primary['questions']:,}", "docs": f"{primary['docs']:,}", "train_questions": f"{dev['train_questions']:,}",
        "adapt_questions": f"{primary['adapt_questions']:,}", "seeds": ", ".join(map(str, primary["seeds"])),
        "silver_tau": f"{primary['silver_vs_verified_tau']:.2f}",
        "agent_acc": pct(m["agent"]["verifiable_acc"]), "agent_wrong": pct(m["agent"]["wrong_answer_rate"]),
        "unchecked_wrong": pct(m["agent_unchecked"]["wrong_answer_rate"]), "unchecked_abstain": pct(m["agent_unchecked"]["unanswerable_acc"]),
        "agent_abstain": pct(m["agent"]["unanswerable_acc"]), "bm25_acc": pct(m["bm25"]["verifiable_acc"]),
        "agent_hop": pct(m["agent"]["multi_hop_acc"]), "rerank_hop": pct(m["hybrid_rerank"]["multi_hop_acc"]),
        "agent_calls": f"{m['agent']['calls']:.2f}", "sym_kappa": f"{jd['symbol_consistency']['kappa']:.2f}",
        "xenc_kappa": f"{jd['cross_encoder']['kappa']:.2f}", "agree_kappa": f"{jd['agreement']['kappa']:.2f}",
        "overlap_kappa": f"{jd['overlap']['kappa']:.2f}",
        "self_desc": pct(m["dense_self"]["described_r1"]), "adapt_desc": pct(m["dense_adapted"]["described_r1"]),
        "bm25_desc": pct(m["bm25"]["described_r1"]), "hybrid_desc": pct(m["hybrid"]["described_r1"]),
        "rerank_desc": pct(m["hybrid_rerank"]["described_r1"]),
        "ft_r1": pct(m["dense_ft"]["answerable_r1"]), "adapt_r1": pct(m["dense_adapted"]["answerable_r1"]),
        "dev_ft_r1": pct(dev["systems"]["dense_ft"]["answerable_r1"]),
    }
    text = (ROOT / "docs" / "README.template.md").read_text(encoding="utf-8")
    text = re.sub(r"\{\{(\w+)\}\}", lambda x: vars_[x.group(1)], text)
    (ROOT / "README.md").write_text(text, encoding="utf-8")
    return f"README.md and web/public/data/report.json from {data['primary']} results"
