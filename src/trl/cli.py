"""trl: the lab's command line.

  trl corpus    rebuild the docs snapshot from installed libraries (changes the data; not part of a normal run)
  trl dev       train and evaluate on dev libraries for every dev seed     -> reports/dev.json
  trl heldout   lock, then train and evaluate on held-out libraries once  -> reports/heldout.json
  trl report    regenerate README.md and web/public/data/report.json
  trl check     verify the held-out lock and print every claim
  trl ask LIB QUESTION   answer one question with the lexical agent
"""
from __future__ import annotations

import json
import sys

import yaml

from .paths import CONFIG, REPORTS, ROOT


def _cfg() -> dict:
    return yaml.safe_load((CONFIG / "lab.yml").read_text(encoding="utf-8"))


def _save(name: str, data: dict) -> None:
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"{name}.json").write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def _claims(report: dict) -> list[dict]:
    from .lab.contract import evaluate
    return evaluate(report, yaml.safe_load((CONFIG / "evals.yml").read_text(encoding="utf-8")))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0] if argv else ""
    if cmd == "corpus":
        from .corpus.extract import write_snapshot
        print(write_snapshot(ROOT / "data" / "corpus"))
    elif cmd == "dev":
        from .lab.study import study
        _save("dev", study("dev", _cfg()))
        print("wrote reports/dev.json")
    elif cmd == "heldout":
        from .lab import lock
        if lock.LOCK.exists():
            print("held-out already ran; see reports/heldout.lock", file=sys.stderr)
            return 1
        from .lab.study import study
        _save("heldout", study("held_out", _cfg()))
        lock.write()
        for c in _claims(json.loads((REPORTS / "heldout.json").read_text())):
            print(("holds   " if c["passed"] else "BROKEN  ") + c["id"])
    elif cmd == "report":
        from .lab.report import build
        print(build())
    elif cmd == "check":
        from .lab import lock
        problems = lock.check()
        path = REPORTS / ("heldout.json" if (REPORTS / "heldout.json").exists() else "dev.json")
        claims = _claims(json.loads(path.read_text()))
        for c in claims:
            print(("holds   " if c["passed"] else "BROKEN  ") + f"{c['id']}: {c['claim']}")
        print(f"{sum(c['passed'] for c in claims)} of {len(claims)} claims hold on {path.stem}")
        for p in problems:
            print("lock: " + p, file=sys.stderr)
        return 1 if problems else 0
    elif cmd == "ask" and len(argv) >= 3:
        from .serve import Ask, ask
        print(ask(Ask(library=argv[1], question=" ".join(argv[2:]))).model_dump_json(indent=1))
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
