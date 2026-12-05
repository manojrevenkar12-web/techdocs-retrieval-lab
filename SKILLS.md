# SKILLS.md

## Add a library
Add it to `LIBRARIES` in `corpus/extract.py` with its split and modules, run `trl corpus`, and commit the new
`data/corpus/<lib>.jsonl.gz`. A held-out library must not be added after the held-out lock.

## Add a question tier
Add templates to both `EVAL_TEMPLATES` and (if it is trainable) `TRAIN_TEMPLATES`, generate it in
`bench/generate.py`, decide how it is scored in `lab/study._correct`, and add a test that its answer comes from the code.

## Add a retriever
Implement `search(question, k) -> Result` in `retrieve/systems.py`, add it to `SYSTEMS` in `lab/study.py` and to the
labels in `lab/report.py` and `web/src/shared/format.ts`. Read its tier table before trusting its average.

## Add a judge
Add a function in `judge/judges.py` that takes the question and the answer but no label, wire it into
`lab/study.run_seed`, and read its κ and τ against verified accuracy before using it anywhere unverifiable.

## Use pretrained models
Swap `BiEncoder` or `CrossEncoder` for a pretrained encoder behind the same `encode` / `score` calls. Keep the
templates disjoint and the held-out libraries untouched; re-run dev before held-out.

## Change the console
The console reads `web/public/data/report.json`. Tokens live only in `web/src/shared/theme.css`. Tests use
`web/src/test/report.fixture.json`; refresh it with `npm run fixture` after `trl report`.
