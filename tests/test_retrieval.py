import random

from trl.answer.reader import read
from trl.corpus.load import doc_text, load
from trl.retrieve import dense as dm
from trl.retrieve import rerank as rm
from trl.retrieve.bm25 import BM25
from trl.retrieve.dense import BiEncoder, Dense
from trl.retrieve.systems import Agent, Result, Single, question_parts, rrf


def test_question_parts_reads_parameter_and_symbol():
    assert question_parts("What is the default value of `axis` in `cumsum`?") == ("axis", "cumsum")
    assert question_parts("NumPy `cumsum`: what does `axis` default to?") == ("axis", "cumsum")
    assert question_parts("In pandas, what is the `how` argument of dropna for?") == ("how", "dropna")
    assert question_parts("How do I get a running total?") == (None, None)


def test_bm25_finds_a_named_function():
    docs = list(load("numpy"))
    bm = BM25([doc_text(d) for d in docs])
    top = bm.search("cumsum cumulative sum along axis", 5)
    assert any(docs[i].name == "cumsum" for i, _ in top)


def test_reader_answers_defaults_and_abstains_on_missing_parameters():
    docs = list(load("numpy"))
    i = next(n for n, d in enumerate(docs) if d.qualname == "numpy.cumsum")
    res = Result([i], [1.0])
    assert read("What is the default value of `axis` in `cumsum`?", res, docs).text == "None"
    assert read("What is the default value of `skipna` in `cumsum`?", res, docs).text is None


def test_agent_follows_see_also_links_to_the_parameter():
    docs = list(load("numpy"))
    i = next(n for n, d in enumerate(docs) if d.qualname == "numpy.cumsum")

    class Fixed:
        def search(self, q, k=10):
            return Result([i], [1.0])

    target = next(d for d in docs if d.name in docs[i].see_also and any(p.has_default for p in d.params))
    p = next(p for p in target.params if p.has_default and p.name not in {x.name for x in docs[i].params})
    res = Agent("agent", Fixed(), docs).search(f"A related function takes `{p.name}`: what does it default to?")
    assert "follow_links" in res.trace
    assert any(p.name in {x.name for x in docs[j].params} for j in res.ranked[:1])


def test_rrf_rewards_agreement():
    assert rrf([[1, 2, 3], [2, 1, 4]])[:2] in ([1, 2], [2, 1])
    assert rrf([[5, 6], [6, 7]])[0] == 6


def test_dense_training_beats_its_untrained_self_on_training_pairs():
    docs = list(load("requests")) + list(load("numpy"))[:150]
    texts = [doc_text(d) for d in docs]
    pairs = dm.self_supervised_pairs(docs, random.Random(0))
    fresh = Dense("fresh", BiEncoder()).index(texts)
    trained = Dense("t", dm.train(BiEncoder(), pairs, texts, epochs=3, seed=0, batch=64)).index(texts)

    def hit(engine):
        return sum(engine.search(q, 5)[0][0] == i for q, i in pairs[:150]) / 150

    assert hit(trained) > hit(fresh) + 0.2


def test_cross_encoder_learns_to_put_the_positive_first():
    docs = list(load("numpy"))[:120]
    texts = [doc_text(d) for d in docs]
    rng = random.Random(1)
    ex = []
    for n, d in enumerate(docs):
        negs = rng.sample([m for m in range(len(docs)) if m != n], 3)
        ex.append((d.summary, [texts[n]] + [texts[m] for m in negs], [(0.5, 0.5)] * 4))
    rr = rm.train(ex, epochs=4, seed=0)
    wins = sum(int(rr.score(q, ds, f).argmax() == 0) for q, ds, f in ex[:60])
    assert wins / 60 > 0.5


def test_single_wraps_an_engine():
    docs = list(load("requests"))
    res = Single("bm25", BM25([doc_text(d) for d in docs])).search("send a GET request", 3)
    assert len(res.ranked) == 3 and res.calls == 1
