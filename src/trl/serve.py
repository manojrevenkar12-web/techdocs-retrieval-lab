"""HTTP service: ask a question about a library's docs, get an answer with its citation or an explicit abstention.

By default it runs on BM25 plus the agent and the extractive reader, so it starts in a second. `trl dev` trains the
neural models; the study numbers in the README come from those.
"""
from __future__ import annotations

from functools import cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .answer.reader import read
from .corpus.extract import LIBRARIES
from .corpus.load import doc_text, load
from .retrieve.bm25 import BM25
from .retrieve.systems import Agent, Single

app = FastAPI(title="techdocs-retrieval-lab", version="0.1.0")


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    library: str = Field(description="One of the libraries in the corpus, e.g. numpy or pandas")


class Citation(BaseModel):
    symbol: str
    signature: str
    summary: str


class Reply(BaseModel):
    answer: str | None
    abstained: bool
    kind: str
    citation: Citation | None
    trace: list[str]
    retrieval_calls: int


@cache
def _engine(lib: str):
    docs = list(load(lib))
    base = Single("bm25", BM25([doc_text(d) for d in docs]))
    return docs, Agent("agent", base, docs)


@app.get("/libraries")
def libraries() -> dict:
    return {lib: {"split": spec["split"], "documents": len(load(lib))} for lib, spec in LIBRARIES.items()}


@app.post("/ask", response_model=Reply)
def ask(body: Ask) -> Reply:
    if body.library not in LIBRARIES:
        raise HTTPException(422, f"unknown library {body.library!r}")
    docs, agent = _engine(body.library)
    res = agent.search(body.question, 10)
    ans = read(body.question, res, docs)
    cit = None
    if ans.cited is not None:
        d = docs[ans.cited]
        cit = Citation(symbol=d.qualname, signature=d.signature, summary=d.summary)
    return Reply(answer=ans.text, abstained=ans.text is None, kind=ans.kind, citation=cit, trace=res.trace, retrieval_calls=res.calls)
