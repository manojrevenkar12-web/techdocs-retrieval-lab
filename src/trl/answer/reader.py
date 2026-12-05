"""Turns retrieved documents into an answer, or into an explicit "the docs do not say".

The reader is extractive: it reads parameter facts and summaries from the documents it was given and never invents a
value. Abstaining is an answer: for a question about a parameter that does not exist, it is the right one.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..corpus.extract import Doc
from ..retrieve.systems import Result, question_parts


@dataclass
class Answer:
    text: str | None          # None means the reader abstained
    kind: str                 # default | describe_param | which_symbol | abstain
    cited: int | None         # document index the answer comes from
    param: str | None = None


def _sources(res: Result, docs: list[Doc], target: str | None, look: int) -> list[int]:
    """Documents allowed to answer. If the question names a symbol and that symbol was retrieved, only its documents:
    a parameter found on some *other* function is not an answer about this one."""
    if target:
        named = [i for i in res.ranked if docs[i].name.lower() == target.lower()]
        if named:
            return named
    return res.ranked[:look]


def read(question: str, res: Result, docs: list[Doc], look: int = 3, symbol_check: bool = True) -> Answer:
    p, target = question_parts(question)
    sources = _sources(res, docs, target if symbol_check else None, look)
    asks_default = bool(re.search(r"\bdefault|don't pass|value does it use", question, re.I))
    if p and asks_default:
        for i in sources:
            for x in docs[i].params:
                if x.name == p and x.has_default:
                    return Answer(x.default, "default", i, p)
        return Answer(None, "abstain", None, p)
    if p:
        for i in sources:
            for x in docs[i].params:
                if x.name == p:
                    return Answer(x.desc or f"`{p}` (no description in the docs)", "describe_param", i, p)
        return Answer(None, "abstain", None, p)
    if not res.ranked:
        return Answer(None, "abstain", None)
    top = res.ranked[0]
    return Answer(docs[top].qualname, "which_symbol", top)
