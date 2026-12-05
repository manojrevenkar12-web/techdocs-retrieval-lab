from trl.bench.generate import EVAL_TEMPLATES, TRAIN_TEMPLATES, VERIFIABLE, generate, is_eval_doc
from trl.corpus.extract import LIBRARIES
from trl.corpus.load import libraries, load, load_split


def test_corpus_snapshot_has_every_library_and_real_facts():
    for lib in LIBRARIES:
        docs = load(lib)
        assert len(docs) > 20
        assert all(d.lib == lib and d.summary for d in docs)
    assert set(libraries("dev")).isdisjoint(libraries("held_out"))
    cumsum = next(d for d in load("numpy") if d.qualname == "numpy.cumsum")
    assert any(p.name == "axis" and p.default == "None" for p in cumsum.params)


def test_generation_is_deterministic_and_answers_come_from_the_code():
    docs = [d for d in load_split("held_out")][:300]
    a = generate(docs, purpose="eval", per_tier=20, seed=7)
    b = generate(docs, purpose="eval", per_tier=20, seed=7)
    assert [q.text for q in a] == [q.text for q in b]
    by_id = {d.id: d for d in docs}
    for q in a:
        if q.tier == "default":
            assert any(p.name == q.param and p.default == q.answer for p in by_id[q.gold].params)
        if q.tier == "unanswerable":
            assert q.gold is None and q.answer is None
    assert {q.tier for q in a} >= {"named", "default", "described", "unanswerable"}


def test_training_and_eval_templates_never_overlap():
    ev = {t for ts in EVAL_TEMPLATES.values() for t in ts}
    tr = {t for ts in TRAIN_TEMPLATES.values() for t in ts}
    assert ev.isdisjoint(tr)
    train = generate(load_split("dev")[:200], purpose="train", per_tier=10**6, seed=1)
    assert not any(q.tier in VERIFIABLE[1:] for q in train)


def test_described_questions_hide_the_symbol_name():
    qs = generate(load_split("dev"), purpose="eval", per_tier=50, seed=3)
    described = [q for q in qs if q.tier == "described"]
    names = {d.id: d.name for d in load_split("dev")}
    leaked = sum(f" {names[q.gold]} " in f" {q.text} " for q in described if len(names[q.gold]) > 3)
    assert leaked / len(described) < 0.05


def test_one_in_five_dev_documents_is_kept_out_of_training():
    dev = load_split("dev")
    share = sum(is_eval_doc(d.id) for d in dev) / len(dev)
    assert 0.15 < share < 0.25
