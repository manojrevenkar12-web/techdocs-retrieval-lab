"""Tokenisation shared by every retriever: identifiers split into words, plus hashed character trigrams."""
from __future__ import annotations

import re
import zlib

_WORD = re.compile(r"[A-Za-z][a-z]*|[A-Z]+(?![a-z])|\d+")
STOP = frozenset("""a an the of to in for on and or is are be by with as at it this that from if not can how do does what which
when i my me we you your use using used get set into than then its was were will would should could there their these those
any all some each per also may might must one two""".split())


def words(text: str) -> list[str]:
    """Lower-cased words; identifiers like `fill_value` or `GroupBy` are split into their parts."""
    out = []
    for raw in re.findall(r"[A-Za-z0-9_]+", text):
        parts = [p.lower() for p in _WORD.findall(raw)] if ("_" in raw or not raw.islower()) else [raw.lower()]
        if len(parts) > 1:
            out.append(raw.lower())
        out.extend(parts)
    return out


def content_words(text: str) -> list[str]:
    return [w for w in words(text) if w not in STOP and len(w) > 1]


def hashed(text: str, buckets: int, max_len: int = 256) -> list[int]:
    """Word and character-trigram ids for the neural models (no vocabulary file to ship)."""
    ids = []
    for w in content_words(text)[:max_len]:
        ids.append(zlib.crc32(w.encode()) % buckets)
        padded = f"<{w}>"
        for i in range(len(padded) - 2):
            ids.append(zlib.crc32(padded[i: i + 3].encode()) % buckets)
    return ids or [0]
