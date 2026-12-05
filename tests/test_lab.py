import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from trl.answer.reader import Answer
from trl.corpus.load import doc_text, load
from trl.judge import judges
from trl.lab import lock
from trl.lab.contract import evaluate
from trl.retrieve.bm25 import BM25
from trl.serve import app

SRC = Path(__file__).resolve().parents[1] / "src" / "trl"


def test_systems_and_judges_never_read_the_gold_label():
    for folder in ("retrieve", "answer", "judge"):
        for f in (SRC / folder).glob("*.py"):
            text = f.read_text(encoding="utf-8")
            assert not re.search(r"\.gold\b|\.tier\b|\bq\.answer\b", text), f"{f.name} reads a label"


def test_overlap_judge_rejects_a_citation_without_the_parameter():
    docs = list(load("numpy"))
    bm = BM25([doc_text(d) for d in docs])
    i = next(n for n, d in enumerate(docs) if d.qualname == "numpy.cumsum")
    bad = Answer("None", "default", i, "skipna")
    good = Answer("None", "default", i, "axis")
    assert not judges.overlap("default of `skipna` in `cumsum`?", bad, docs, bm, "cumsum", 0.5)
    assert judges.overlap("What is the default value of `axis` in `cumsum`?", good, docs, bm, "cumsum", 0.5)


def test_contract_compares_numbers_by_path():
    report = {"systems": {"a": {"x": 0.5}, "b": {"x": 0.2}}}
    contract = {"checks": [{"id": "c", "owner": "o", "claim": "a beats b", "metric": "systems.a.x", "op": "gt", "compare": "systems.b.x"},
                           {"id": "r", "owner": "o", "claim": "ratio", "metric": "systems.b.x", "ratio_to": "systems.a.x", "op": "lt", "value": 0.5}]}
    assert [c["passed"] for c in evaluate(report, contract)] == [True, True]


def test_lock_covers_configs_and_decision_code():
    names = {p.name for p in lock.decision_files()}
    assert {"lab.yml", "evals.yml", "study.py", "build.py", "generate.py", "dense.py"} <= names
    assert "serve.py" not in names


def test_service_answers_and_abstains():
    client = TestClient(app)
    ok = client.post("/ask", json={"library": "numpy", "question": "What is the default value of `axis` in `cumsum`?"}).json()
    assert ok["answer"] == "None" and ok["citation"]["symbol"].endswith("cumsum")
    no = client.post("/ask", json={"library": "numpy", "question": "What is the default value of `skipna` in `cumsum`?"}).json()
    assert no["abstained"] is True
    assert client.post("/ask", json={"library": "nope", "question": "hello there"}).status_code == 422
    assert "pandas" in client.get("/libraries").json()


def test_committed_reports_are_valid_json():
    for p in (SRC.parents[1] / "reports").glob("*.json"):
        json.loads(p.read_text())
