"""Loads the committed corpus snapshot."""
from __future__ import annotations

import gzip
import json
from functools import cache
from pathlib import Path

from .extract import LIBRARIES, Doc, Param

ROOT = Path(__file__).resolve().parents[3]
CORPUS = ROOT / "data" / "corpus"


def _doc(row: dict) -> Doc:
    row = dict(row)
    row["params"] = [Param(**p) for p in row["params"]]
    return Doc(**row)


@cache
def load(lib: str) -> tuple[Doc, ...]:
    with gzip.open(CORPUS / f"{lib}.jsonl.gz", "rt", encoding="utf-8") as fh:
        return tuple(_doc(json.loads(line)) for line in fh)


def libraries(split: str) -> list[str]:
    return [lib for lib, spec in LIBRARIES.items() if spec["split"] == split]


def load_split(split: str) -> list[Doc]:
    return [d for lib in libraries(split) for d in load(lib)]


def doc_text(d: Doc) -> str:
    """What a retriever indexes: name, signature and docstring."""
    return f"{d.qualname}\n{d.signature}\n{d.text}"
