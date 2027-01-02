import asyncio

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.services import rag_engine
from app.services.rag_engine import ASRS_URL, REFUSAL, RagEngine, select_sources
from app.services.reranker import Reranker

CHUNKS = {
    "c1": {
        "chunk_id": "c1",
        "text": "smoke in the cabin",
        "metadata": {
            "acn": "1",
            "date": "2021-01",
            "aircraft": "A320",
            "flight_phase": "Cruise",
            "sha256": "abc",
            "ingested_at": "2026-01-01T00:00:00Z",
        },
    },
    "c2": {"chunk_id": "c2", "text": "odor on descent", "metadata": {"acn": "2"}},
}


class FakeHybrid:
    def __init__(self, ids=("c1", "c2")):
        self.ids = list(ids)

    async def search(self, query, top_k=20, candidates=20, allowed=None):
        self.allowed = allowed
        return self.ids[:top_k] if query.strip() else []


class ForbiddenLLM(GenericFakeChatModel):
    def _stream(self, *args, **kwargs):
        raise AssertionError("le LLM ne doit pas etre appele")


class BrokenLLM(GenericFakeChatModel):
    def _stream(self, *args, **kwargs):
        raise ConnectionError("LLM injoignable")


def fake_llm(answer="Reported smoke [1]."):
    return GenericFakeChatModel(messages=iter([AIMessage(content=answer)]))


def make_engine(llm=None, raw=0.0, ids=("c1", "c2"), **options):
    # Un score brut de 0 donne 0.5 apres la sigmoide
    reranker = Reranker(lambda query, texts: [raw] * len(texts))
    return RagEngine(FakeHybrid(ids), reranker, CHUNKS, llm or fake_llm(), **options)


def collect(generator):
    async def run():
        return [event async for event in generator]

    return asyncio.run(run())


def answer_of(events):
    return "".join(e["content"] for e in events if e["type"] == "token")


def test_events_come_in_order():
    events = collect(make_engine().query_rag("smoke"))
    types = [e["type"] for e in events]

    assert types[:3] == ["status", "status", "sources"]
    assert set(types[3:-1]) == {"token"}
    assert types[-1] == "done"
    assert [e["message"] for e in events[:2]] == ["Recherche hybride...", "Reranking..."]
    assert answer_of(events) == "Reported smoke [1]."


def test_citations_have_all_fields():
    citation = collect(make_engine().query_rag("smoke"))[2]["citations"][0]

    assert citation == {
        "index": 1,
        "chunk_id": "c1",
        "text": "smoke in the cabin",
        "score": 0.5,
        "acn": "1",
        "date": "2021-01",
        "aircraft": "A320",
        "flight_phase": "Cruise",
        "sha256": "abc",
        "ingested_at": "2026-01-01T00:00:00Z",
        "source_url": ASRS_URL,
    }


def test_source_url_from_metadata_is_kept():
    chunk = {
        "chunk_id": "c1",
        "text": "x",
        "score": 0.5,
        "metadata": {"source_url": "https://example.org/report"},
    }

    assert rag_engine.to_citation(1, chunk)["source_url"] == "https://example.org/report"


def test_warm_up_searches_and_reranks_without_the_llm():
    searches, reranked = [], []

    class SpyHybrid(FakeHybrid):
        async def search(self, query, top_k=20, candidates=20, allowed=None):
            searches.append((top_k, candidates))
            return await super().search(query, top_k, candidates)

    def scorer(query, texts):
        reranked.append(len(texts))
        return [0.0] * len(texts)

    chunks = {f"c{i}": {"chunk_id": f"c{i}", "text": "x"} for i in range(10)}
    engine = RagEngine(
        SpyHybrid(), Reranker(scorer), chunks, ForbiddenLLM(messages=iter([])), candidates=7
    )

    asyncio.run(engine.warm_up())

    assert searches == [(7, 7)]
    assert reranked == [7]


@pytest.mark.parametrize(
    "options, query",
    [
        ({"raw": -10.0}, "smoke"),  # score trop bas
        ({"ids": ()}, "smoke"),  # aucun extrait
        ({}, "   "),  # question vide
    ],
)
def test_refusal_does_not_call_the_llm(options, query):
    engine = make_engine(llm=ForbiddenLLM(messages=iter([])), **options)

    events = collect(engine.query_rag(query))

    assert [e["type"] for e in events] == ["status", "status", "sources", "token", "done"]
    assert events[2]["citations"] == []
    assert answer_of(events) == REFUSAL
    assert events[-1]["refused"] is True
    assert events[-1]["latencies"]["llm_ms"] == 0
    assert events[-1]["missing_citations"] is False


@pytest.mark.parametrize("threshold, refused", [(0.49, False), (0.5, False), (0.51, True)])
def test_threshold(threshold, refused):
    events = collect(make_engine(threshold=threshold).query_rag("smoke"))

    assert events[-1]["refused"] is refused


def test_invalid_citations_are_reported():
    llm = fake_llm("A [1]. B [3]. C [2, 7]. D [0]. At [Runway] 27.")

    done = collect(make_engine(llm=llm).query_rag("smoke"))[-1]

    assert done["invalid_citations"] == [0, 3, 7]


@pytest.mark.parametrize(
    "answer, missing",
    [
        ("Reported smoke [1].", False),  # citee
        ("Reported smoke.", True),  # non citee
        ("Reported smoke [3].", True),  # seulement un numero invalide
        ("Reported smoke [0].", True),
        ("Reported smoke [1, 2].", False),  # plusieurs numeros
        ("A [1]. B [7].", False),  # une citation valide suffit
    ],
)
def test_missing_citations(answer, missing):
    done = collect(make_engine(llm=fake_llm(answer)).query_rag("smoke"))[-1]

    assert done["missing_citations"] is missing


def test_done_has_all_fields():
    done = collect(make_engine().query_rag("smoke"))[-1]

    assert set(done) == {
        "type",
        "refused",
        "confidence",
        "best_score",
        "ttft_ms",
        "total_latency_ms",
        "latencies",
        "invalid_citations",
        "missing_citations",
    }
    assert set(done["latencies"]) == {"search_ms", "rerank_ms", "llm_ms"}
    assert done["confidence"] == done["best_score"] == 0.5
    assert 0 <= done["ttft_ms"] <= done["total_latency_ms"]
    assert done["invalid_citations"] == []


def test_reranker_gets_the_acronym_and_llm_gets_the_question():
    reranked, prompts = [], []

    class SpyLLM(GenericFakeChatModel):
        def _stream(self, messages, *args, **kwargs):
            prompts.append(messages[-1].content)
            return super()._stream(messages, *args, **kwargs)

    def scorer(query, texts):
        reranked.append(query)
        return [0.0] * len(texts)

    llm = SpyLLM(messages=iter([AIMessage(content="ok [1]")]))
    engine = RagEngine(FakeHybrid(), Reranker(scorer), CHUNKS, llm)
    question = "Which resolution advisories were reported?"

    collect(engine.query_rag(question))

    assert reranked == ["Which RA were reported?"]
    assert len(prompts) == 1
    assert prompts[0].endswith(f"Question: {question}")


def test_filters_are_resolved_and_passed_to_the_search():
    engine = make_engine()

    collect(engine.query_rag("smoke", filters={"aircraft": "a32"}))

    assert engine.hybrid.allowed == {"aircraft": {"A320"}}


@pytest.mark.parametrize("filters", [None, {}, {"aircraft": None, "year_min": None}])
def test_without_filter_the_search_is_not_limited(filters):
    engine = make_engine()

    collect(engine.query_rag("smoke", filters=filters))

    assert not engine.hybrid.allowed


def test_unknown_filter_is_an_error():
    with pytest.raises(ValueError, match="acn"):
        collect(make_engine().query_rag("smoke", filters={"acn": "1"}))


def test_unknown_chunk_id_is_a_clear_error():
    engine = make_engine(llm=ForbiddenLLM(messages=iter([])), ids=("c1", "absent"))

    with pytest.raises(RuntimeError, match="absent.*backend.scripts.index_local"):
        collect(engine.query_rag("smoke"))


def test_llm_errors_are_not_hidden():
    engine = make_engine(llm=BrokenLLM(messages=iter([])))

    with pytest.raises(ConnectionError):
        collect(engine.query_rag("smoke"))


def test_module_function_uses_the_engine(monkeypatch):
    monkeypatch.setattr(rag_engine, "_engine", None)
    rag_engine.set_engine(make_engine())

    events = collect(rag_engine.query_rag("smoke", top_k=1))

    assert len(events[2]["citations"]) == 1


def test_missing_engine_gives_a_clear_error(monkeypatch):
    monkeypatch.setattr(rag_engine, "_engine", None)

    with pytest.raises(RuntimeError, match="set_engine"):
        collect(rag_engine.query_rag("smoke"))


def ranked_chunk(chunk_id, score, acn=None):
    metadata = {"acn": acn} if acn else {}
    return {"chunk_id": chunk_id, "text": chunk_id, "score": score, "metadata": metadata}


def ids_of(chunks):
    return [chunk["chunk_id"] for chunk in chunks]


def test_select_drops_low_scores():
    ranked = [ranked_chunk("a", 0.9), ranked_chunk("b", 0.05), ranked_chunk("c", 0.04)]

    assert ids_of(select_sources(ranked, 5, 0.05, 2)) == ["a", "b"]


def test_select_limits_each_report_and_keeps_order():
    ranked = [
        ranked_chunk("a", 0.9, "1"),
        ranked_chunk("b", 0.8, "1"),
        ranked_chunk("c", 0.7, "1"),
        ranked_chunk("d", 0.6, "2"),
    ]

    assert ids_of(select_sources(ranked, 5, 0.05, 2)) == ["a", "b", "d"]


def test_select_does_not_limit_chunks_without_acn():
    ranked = [ranked_chunk(name, 0.9) for name in "abc"]

    assert ids_of(select_sources(ranked, 5, 0.05, 1)) == ["a", "b", "c"]


def test_select_stops_at_top_k():
    ranked = [ranked_chunk(name, 0.9) for name in "abc"]

    assert ids_of(select_sources(ranked, 2, 0.05, 2)) == ["a", "b"]


def run_with_scores(raw_scores, acn="1", top_k=5, **options):
    """Question posee a un moteur dont le reranker donne les scores bruts voulus."""
    chunks = {
        name: {"chunk_id": name, "text": name, "metadata": {"acn": acn}} for name in raw_scores
    }
    reranker = Reranker(lambda query, texts: [raw_scores[t] for t in texts])
    engine = RagEngine(FakeHybrid(chunks), reranker, chunks, fake_llm(), **options)
    return collect(engine.query_rag("smoke", top_k=top_k))


def test_next_report_chunks_fill_the_free_places():
    chunks = {
        name: {"chunk_id": name, "text": name, "metadata": {"acn": name[0]}}
        for name in ["a1", "a2", "a3", "b1"]
    }
    raw = {"a1": 3.0, "a2": 2.0, "a3": 1.0, "b1": 0.0}
    reranker = Reranker(lambda query, texts: [raw[t] for t in texts])
    engine = RagEngine(FakeHybrid(chunks), reranker, chunks, fake_llm())

    events = collect(engine.query_rag("smoke", top_k=3))

    # b1 est 4e au reranking : il n'est garde que si tous les candidats reviennent
    assert ids_of(events[2]["citations"]) == ["a1", "a2", "b1"]


def test_confidence_is_the_mean_of_kept_sources():
    events = run_with_scores({"a": 0.0, "b": -10.0})

    assert ids_of(events[2]["citations"]) == ["a"]
    assert events[-1]["confidence"] == events[-1]["best_score"] == 0.5


def test_best_chunk_is_kept_even_if_min_score_is_above_it():
    events = run_with_scores({"a": 0.0}, min_score=0.9)

    assert ids_of(events[2]["citations"]) == ["a"]
    assert events[-1]["refused"] is False


def test_top_k_zero_refuses():
    events = run_with_scores({"a": 0.0}, top_k=0)

    assert events[-1]["refused"] is True
    assert answer_of(events) == REFUSAL
