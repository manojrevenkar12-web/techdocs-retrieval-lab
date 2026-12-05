# AGENTS.md

Rules for anyone, person or agent, changing this repository.

## Invariants

1. **No human labels.** Every benchmark is written from the documentation. Retrieval is scored by provenance (the
   document a question was written from, or one with the same name); answers are scored only where the code proves
   them: parameter defaults read from signatures, two-hop defaults through "See Also", and parameters that do not exist.
2. **Systems and judges never read the label.** Nothing under `retrieve/`, `answer/` or `judge/` reads
   `Question.gold`, `.answer` or `.tier`; a test parses the source to check.
3. **Training never sees evaluation phrasing.** Training questions use `TRAIN_TEMPLATES`; benchmarks use
   `EVAL_TEMPLATES`; they are disjoint. One dev document in five is never used for training.
4. **Held-out libraries are a new customer.** pandas, scikit-learn and SQLAlchemy are never used to train or tune.
   The only thing that touches them before scoring is label-free adaptation from their own documents.
5. **Same questions, same seeds.** Every system answers the same benchmark; training seeds are fixed in `configs/lab.yml`.
6. **Held-out runs once.** `trl heldout` refuses when `reports/heldout.lock` exists; `trl check` fails if a config,
   a decision file or the held-out report changed afterwards. Every attempt is logged in `docs/HELDOUT_LOG.md`.
7. **Generated files are generated.** README.md and `web/public/data/report.json` come from `trl report`; CI fails
   if they differ. Edit `docs/README.template.md`.
8. **The reader cites or abstains.** It answers only from a document it retrieved and, when the question names a
   symbol, only from that symbol's documents.

## Commands

```bash
pip install -e ".[dev]" && pytest -q && ruff check .
trl dev && trl report && trl check          # dev libraries, ~35 min on 2 cores
trl ask numpy 'What is the default value of `axis` in `cumsum`?'
uvicorn trl.serve:app
cd web && npm ci && npm test && npm run build
```

## Layout

- `src/trl/corpus`: the docs snapshot (`data/corpus`, built by `trl corpus` from installed libraries)
- `src/trl/bench`: question generation, tiers and templates
- `src/trl/retrieve`: BM25, dense bi-encoder, cross-encoder, hybrid, agent
- `src/trl/answer`: the extractive reader; `src/trl/judge`: reference-free judges
- `src/trl/lab`: build (training), study, contract, lock, report; `src/trl/serve.py`: HTTP service
- `web/`: the console, feature folders under `src/features`
