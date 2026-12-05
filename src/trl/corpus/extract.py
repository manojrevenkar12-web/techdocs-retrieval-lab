"""Builds the corpus from documentation that ships with real Python libraries.

Each document is one public function, class or method: its signature, its docstring and the facts that can be read
from the code itself (parameter names and defaults). Those facts are what let the lab check answers without any
human labels. The snapshot is committed under data/corpus so every run sees the same text, whatever versions are
installed later.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib
import inspect
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Dev libraries are used to build, train and tune everything. Held-out libraries are never seen until the locked run:
# they stand in for a new customer's docs.
LIBRARIES: dict[str, dict] = {
    "numpy": {"split": "dev", "modules": ["numpy", "numpy.linalg", "numpy.fft", "numpy.polynomial.polynomial"]},
    "scipy": {"split": "dev", "modules": ["scipy.stats", "scipy.linalg", "scipy.optimize", "scipy.signal", "scipy.interpolate",
                                          "scipy.integrate", "scipy.spatial.distance", "scipy.special"]},
    "networkx": {"split": "dev", "modules": ["networkx"]},
    "python": {"split": "dev", "modules": ["os", "os.path", "json", "re", "itertools", "functools", "collections", "shutil",
                                           "subprocess", "statistics", "math", "textwrap", "csv", "heapq", "bisect", "glob",
                                           "tempfile", "hashlib", "urllib.parse", "string", "random", "time", "copy",
                                           "pathlib.Path", "datetime.datetime", "logging", "argparse.ArgumentParser"]},
    "requests": {"split": "dev", "modules": ["requests", "requests.Session"]},
    "pandas": {"split": "held_out", "modules": ["pandas", "pandas.DataFrame", "pandas.Series"]},
    "sklearn": {"split": "held_out", "modules": ["sklearn.linear_model", "sklearn.ensemble", "sklearn.cluster", "sklearn.preprocessing",
                                                 "sklearn.model_selection", "sklearn.metrics", "sklearn.decomposition",
                                                 "sklearn.feature_extraction.text", "sklearn.impute", "sklearn.neighbors",
                                                 "sklearn.svm", "sklearn.tree", "sklearn.pipeline"]},
    "sqlalchemy": {"split": "held_out", "modules": ["sqlalchemy", "sqlalchemy.orm"]},
}
MAX_DOCS_PER_LIBRARY = 900
MAX_CHARS = 1800


@dataclass
class Param:
    name: str
    has_default: bool
    default: str | None
    desc: str = ""


@dataclass
class Doc:
    id: str
    lib: str
    split: str
    qualname: str
    name: str
    kind: str
    signature: str
    summary: str
    text: str
    params: list[Param] = field(default_factory=list)
    see_also: list[str] = field(default_factory=list)


def _resolve(path: str):
    parts = path.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        for p in parts[i:]:
            obj = getattr(obj, p)
        return obj
    raise ImportError(path)


def _members(path: str):
    obj = _resolve(path)
    names = getattr(obj, "__all__", None) if inspect.ismodule(obj) else None
    if names is None:
        names = [n for n in dir(obj) if not n.startswith("_")]
    for n in sorted(set(names)):
        try:
            m = getattr(obj, n)
        except Exception:  # noqa: BLE001 - some attributes raise on access
            continue
        if inspect.ismodule(m):
            continue
        if callable(m) or isinstance(m, property):
            yield n, m


_SECTION = re.compile(r"^(Parameters|Returns|Yields|Raises|See Also|Notes|Examples|References|Attributes|Methods|Warnings)\n-{3,}\n", re.M)


def _sections(doc: str) -> dict[str, str]:
    marks = list(_SECTION.finditer(doc))
    out = {"_head": doc[: marks[0].start()] if marks else doc}
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(doc)
        out[m.group(1)] = doc[m.end(): end]
    return out


def _param_descs(sections: dict[str, str], doc: str) -> dict[str, str]:
    descs: dict[str, str] = {}
    block = sections.get("Parameters", "")
    current = None
    for line in block.splitlines():
        if line and not line.startswith(" "):
            current = line.split(" : ")[0].strip().split(",")[0].strip().lstrip("*")
            descs[current] = ""
        elif current and line.strip():
            descs[current] = (descs[current] + " " + line.strip()).strip()
    for m in re.finditer(r":param\s+(?:\w+\s+)?(\w+):\s*(.+)", doc):
        descs.setdefault(m.group(1), m.group(2).strip())
    return descs


def _see_also(sections: dict[str, str]) -> list[str]:
    names = []
    for line in sections.get("See Also", "").splitlines():
        if line and not line.startswith(" "):
            for part in line.split(" : ")[0].split(","):
                part = part.strip().strip("`").split(".")[-1]
                if re.fullmatch(r"[A-Za-z_]\w*", part):
                    names.append(part)
    return names


def _doc_for(lib: str, split: str, module: str, name: str, obj) -> Doc | None:
    doc = inspect.getdoc(obj)
    if not doc or len(doc) < 60:
        return None
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        sig = None
    sections = _sections(doc)
    descs = _param_descs(sections, doc)
    params = []
    if sig is not None:
        for p in sig.parameters.values():
            if p.name in ("self", "cls") or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            has = p.default is not inspect.Parameter.empty
            default = repr(p.default) if has else None
            if default is not None and (len(default) > 40 or " at 0x" in default):
                default = None
                has = False
            params.append(Param(p.name, has, default, descs.get(p.name, "")))
    head = sections["_head"].strip()
    summary = re.split(r"\n\s*\n", head)[0].replace("\n", " ").strip()
    if len(summary) < 15:
        return None
    qual = f"{module}.{name}"
    kind = "class" if inspect.isclass(obj) else ("method" if "." in module and module[0].islower() and module.split(".")[-1][0].isupper() else "function")
    return Doc(id=f"{lib}:{qual}", lib=lib, split=split, qualname=qual, name=name, kind=kind,
               signature=f"{name}{sig}" if sig is not None else name, summary=summary, text=doc[:MAX_CHARS],
               params=params, see_also=_see_also(sections))


def extract(lib: str) -> list[Doc]:
    spec = LIBRARIES[lib]
    docs: dict[str, Doc] = {}
    for module in spec["modules"]:
        for name, obj in _members(module):
            d = _doc_for(lib, spec["split"], module, name, obj)
            if d and d.summary not in {x.summary for x in docs.values() if x.name == d.name}:
                docs.setdefault(d.id, d)
    ordered = sorted(docs.values(), key=lambda d: hashlib.sha256(d.id.encode()).hexdigest())
    return sorted(ordered[:MAX_DOCS_PER_LIBRARY], key=lambda d: d.id)


def write_snapshot(root: Path) -> dict[str, int]:
    root.mkdir(parents=True, exist_ok=True)
    counts = {}
    for lib in LIBRARIES:
        docs = extract(lib)
        with gzip.open(root / f"{lib}.jsonl.gz", "wt", encoding="utf-8") as fh:
            for d in docs:
                fh.write(json.dumps(asdict(d), ensure_ascii=False, sort_keys=True) + "\n")
        counts[lib] = len(docs)
    return counts
