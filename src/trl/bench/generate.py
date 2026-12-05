"""Builds benchmarks from documentation alone: no human labels.

Every question is written from one document, so its provenance is known (silver label for retrieval). Three tiers can
be checked exactly against the code: the default value of a parameter, the default of a parameter on a *related*
function (two hops through "See Also"), and questions about parameters that do not exist (the right answer is to
abstain). Training questions and evaluation questions use disjoint templates, so a model cannot learn the phrasing.
"""
from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass

from ..corpus.extract import Doc

TIERS = ("named", "default", "described", "multi_hop", "unanswerable")
VERIFIABLE = ("default", "multi_hop", "unanswerable")


@dataclass
class Question:
    id: str
    text: str
    tier: str
    lib: str
    gold: str | None          # doc id that answers it (None for unanswerable)
    param: str | None
    answer: str | None        # exact expected answer for verifiable tiers
    hop_from: str | None = None
    target: str | None = None  # the symbol the question names, when it names one


LIB_LABEL = {"numpy": "NumPy", "scipy": "SciPy", "networkx": "NetworkX", "python": "Python", "requests": "Requests",
             "pandas": "pandas", "sklearn": "scikit-learn", "sqlalchemy": "SQLAlchemy"}

VERBS = {"return": ["get", "obtain"], "returns": ["get", "obtain"], "compute": ["calculate", "work out"], "calculate": ["work out", "compute"],
         "create": ["build", "make"], "construct": ["build", "make"], "convert": ["turn", "transform"], "find": ["locate", "look up"],
         "perform": ["run", "carry out"], "apply": ["run", "use"], "generate": ["produce", "make"], "test": ["check"],
         "evaluate": ["compute", "work out"], "estimate": ["approximate", "fit"], "remove": ["drop", "delete"], "fit": ["train", "fit"],
         "load": ["read", "open"], "save": ["write", "store"], "check": ["test", "verify"], "draw": ["sample", "pick"], "split": ["divide", "break up"],
         "make": ["build", "create"], "set": ["change", "configure"], "read": ["load", "parse"], "write": ["save", "output"], "count": ["tally", "count"]}
NOUNS = {"elements": "values", "element": "value", "cumulative": "running", "maximum": "largest", "minimum": "smallest",
         "array": "array", "arrays": "arrays", "matrix": "matrix", "number": "count", "sum": "total", "given": "chosen",
         "specified": "chosen", "input": "provided", "values": "entries", "dataframe": "table", "series": "column",
         "graph": "network", "nodes": "vertices", "node": "vertex", "edges": "links", "edge": "link", "string": "text",
         "directory": "folder", "file": "file", "estimator": "model", "samples": "rows", "features": "columns",
         "probability": "likelihood", "distribution": "distribution", "computes": "calculates", "returns": "gives"}

EVAL_TEMPLATES = {
    "named": ["What does the `{p}` parameter of `{name}` do?", "In {lib}, what is the `{p}` argument of {name} for?",
              "Can you explain `{p}` in {lib}'s `{name}`?"],
    "default": ["What is the default value of `{p}` in `{name}`?", "If I don't pass `{p}` to {lib} `{name}`, what value does it use?",
                "{lib} `{name}`: what does `{p}` default to?"],
    "described_verb": ["How do I {para}?", "Is there a {lib} function to {para}?", "{lib}: I need to {para}. What should I call?"],
    "described_noun": ["Which {lib} {kind} provides {para}?", "Where can I find {para} in {lib}?"],
    "multi_hop": ["The {lib} docs for the {kind} that {para} list related functions. One of them takes `{p}`: what does it default to?",
                  "I'm using the {lib} {kind} that {para}. A related function mentioned in its docs has a `{p}` argument. What's its default?"],
    "unanswerable": ["What is the default value of `{p}` in `{name}`?", "{lib} `{name}`: what does `{p}` default to?"],
}
TRAIN_TEMPLATES = {
    "named": ["{name} {p} parameter meaning", "meaning of {p} argument {lib} {name}"],
    "default": ["{name} {p} default", "default {p} for {lib} {name}"],
    "described_verb": ["{para}", "function to {para} {lib}"],
    "described_noun": ["{para}", "{lib} {para}"],
}


def _rng(*parts) -> random.Random:
    return random.Random(int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16))


def _clean_summary(d: Doc) -> str:
    s = re.sub(r"``?[^`]+``?", "", d.summary)
    s = re.sub(r"\([^)]*\)", "", s)
    s = re.sub(r":\w+:`[^`]*`", "", s)
    s = s.split(". ")[0].rstrip(". ")
    for token in {d.name, d.name.lower(), d.qualname}:
        s = re.sub(rf"\b{re.escape(token)}\b", "it", s)
    return re.sub(r"\s+", " ", s).strip()


def paraphrase(d: Doc, rng: random.Random) -> tuple[str, bool] | None:
    """The summary line, reworded and with the symbol's name removed. Returns (text, starts_with_verb)."""
    s = _clean_summary(d)
    ws = s.split()
    if len(ws) < 3 or len(ws) > 24:
        return None
    first = ws[0].lower()
    verb = first in VERBS or first.rstrip("s") in VERBS
    out = []
    for i, w in enumerate(ws):
        low = w.lower().strip(",.;:")
        if i == 0 and verb:
            out.append(rng.choice(VERBS.get(low, VERBS.get(low.rstrip("s"), [low]))))
        elif low in NOUNS and rng.random() < 0.7:
            out.append(NOUNS[low])
        else:
            out.append(w if i else w.lower())
    text = " ".join(out)
    if not verb:
        text = re.sub(r"^(a|an|the)\s+", "", text, flags=re.I)
    return text, verb


def _kind(d: Doc) -> str:
    return {"class": "class", "method": "method"}.get(d.kind, "function")


def generate(docs: list[Doc], *, purpose: str, per_tier: int, seed: int) -> list[Question]:
    """`purpose` is "eval" (benchmarks, eval templates) or "train" (fine-tuning pairs, train templates, no verifiable tiers)."""
    templates = EVAL_TEMPLATES if purpose == "eval" else TRAIN_TEMPLATES
    by_lib_name: dict[tuple[str, str], Doc] = {}
    for d in docs:
        by_lib_name.setdefault((d.lib, d.name), d)
    same_name: dict[tuple[str, str], list[Doc]] = {}
    for d in docs:
        same_name.setdefault((d.lib, d.name), []).append(d)

    def unambiguous_default(d: Doc, p) -> bool:
        """Skip defaults that differ between same-named symbols (DataFrame.dropna vs Series.dropna)."""
        for other in same_name[(d.lib, d.name)]:
            for x in other.params:
                if x.name == p.name and x.default != p.default:
                    return False
        return True

    def exists_anywhere(d: Doc, name: str) -> bool:
        return any(x.name == name for other in same_name[(d.lib, d.name)] for x in other.params)

    out: list[Question] = []
    libs = sorted({d.lib for d in docs})
    for lib in libs:
        pool = [d for d in docs if d.lib == lib]
        rng = _rng(purpose, lib, seed)
        rng.shuffle(pool)
        counts = dict.fromkeys(TIERS, 0)
        all_params = sorted({p.name for d in pool for p in d.params if p.has_default})
        for d in pool:
            label = LIB_LABEL[lib]
            r = _rng(purpose, d.id, seed)
            withdesc = [p for p in d.params if p.desc and len(p.desc) > 20]
            defaults = [p for p in d.params if p.has_default and unambiguous_default(d, p)]

            def add(tier, text, gold, param=None, answer=None, hop_from=None, target=None):
                counts[tier] += 1  # noqa: B023 - defined and used inside the same iteration
                out.append(Question(id=f"{purpose}-{seed}-{len(out)}", text=text, tier=tier, lib=lib, gold=gold,  # noqa: B023
                                    param=param, answer=answer, hop_from=hop_from, target=target))

            if withdesc and counts["named"] < per_tier and r.random() < 0.5:
                p = r.choice(withdesc)
                add("named", r.choice(templates["named"]).format(p=p.name, name=d.name, lib=label), d.id, p.name, target=d.name)
            if defaults and counts["default"] < per_tier and r.random() < 0.5:
                p = r.choice(defaults)
                add("default", r.choice(templates["default"]).format(p=p.name, name=d.name, lib=label), d.id, p.name, p.default, target=d.name)
            para = paraphrase(d, r)
            if para and counts["described"] < per_tier and r.random() < 0.6:
                text, verb = para
                key = "described_verb" if verb else "described_noun"
                add("described", r.choice(templates[key]).format(para=text, lib=label, kind=_kind(d)), d.id)
            if purpose != "eval":
                continue
            if para and para[1] and d.see_also and counts["multi_hop"] < per_tier:
                own = {p.name for p in d.params}
                for name in d.see_also:
                    b = by_lib_name.get((lib, name))
                    cands = [p for p in (b.params if b else []) if p.has_default and p.name not in own and unambiguous_default(b, p)]
                    if b and b.id != d.id and cands:
                        p = r.choice(cands)
                        add("multi_hop", r.choice(templates["multi_hop"]).format(lib=label, kind=_kind(d), para=para[0], p=p.name),
                            b.id, p.name, p.default, hop_from=d.id)
                        break
            if counts["unanswerable"] < per_tier and r.random() < 0.35 and all_params:
                fake = r.choice(all_params)
                if not exists_anywhere(d, fake):
                    add("unanswerable", r.choice(templates["unanswerable"]).format(p=fake, name=d.name, lib=label), None, fake, None, target=d.name)
    return out


def is_eval_doc(doc_id: str) -> bool:
    """One dev document in five is kept out of fine-tuning so dev evaluation is not on training documents."""
    return int(hashlib.sha256(doc_id.encode()).hexdigest(), 16) % 5 == 0
