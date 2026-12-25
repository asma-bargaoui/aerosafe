import asyncio

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.services import rag_engine
from app.services.rag_engine import ASRS_URL, REFUSAL, RagEngine
from app.services.reranker import Reranker

CHUNKS = {
    "c1": {"chunk_id": "c1", "text": "smoke in the cabin",
           "metadata": {"acn": "1", "date": "2021-01", "aircraft": "A320",
                        "flight_phase": "Cruise", "sha256": "abc",
                        "ingested_at": "2026-01-01T00:00:00Z"}},
    "c2": {"chunk_id": "c2", "text": "odor on descent", "metadata": {"acn": "2"}},
}


class FakeHybrid:
    def __init__(self, ids=("c1", "c2")):
        self.ids = list(ids)

    async def search(self, query, top_k=20, candidates=20):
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
        "index": 1, "chunk_id": "c1", "text": "smoke in the cabin", "score": 0.5,
        "acn": "1", "date": "2021-01", "aircraft": "A320", "flight_phase": "Cruise",
        "sha256": "abc", "ingested_at": "2026-01-01T00:00:00Z", "source_url": ASRS_URL,
    }


def test_source_url_from_metadata_is_kept():
    chunk = {"chunk_id": "c1", "text": "x", "score": 0.5,
             "metadata": {"source_url": "https://example.org/report"}}

    assert rag_engine.to_citation(1, chunk)["source_url"] == "https://example.org/report"


def test_warm_up_searches_and_reranks_without_the_llm():
    searches, reranked = [], []

    class SpyHybrid(FakeHybrid):
        async def search(self, query, top_k=20, candidates=20):
            searches.append((top_k, candidates))
            return await super().search(query, top_k, candidates)

    def scorer(query, texts):
        reranked.append(len(texts))
        return [0.0] * len(texts)

    chunks = {f"c{i}": {"chunk_id": f"c{i}", "text": "x"} for i in range(10)}
    engine = RagEngine(SpyHybrid(), Reranker(scorer), chunks,
                       ForbiddenLLM(messages=iter([])), candidates=7)

    asyncio.run(engine.warm_up())

    assert searches == [(7, 7)]
    assert reranked == [7]


@pytest.mark.parametrize("options, query", [
    ({"raw": -10.0}, "smoke"),  # score trop bas
    ({"ids": ()}, "smoke"),     # aucun extrait
    ({}, "   "),                # question vide
])
def test_refusal_does_not_call_the_llm(options, query):
    engine = make_engine(llm=ForbiddenLLM(messages=iter([])), **options)

    events = collect(engine.query_rag(query))

    assert [e["type"] for e in events] == ["status", "status", "sources", "token", "done"]
    assert events[2]["citations"] == []
    assert answer_of(events) == REFUSAL
    assert events[-1]["refused"] is True
    assert events[-1]["latencies"]["llm_ms"] == 0


@pytest.mark.parametrize("threshold, refused", [(0.49, False), (0.5, False), (0.51, True)])
def test_threshold(threshold, refused):
    events = collect(make_engine(threshold=threshold).query_rag("smoke"))

    assert events[-1]["refused"] is refused


def test_invalid_citations_are_reported():
    llm = fake_llm("A [1]. B [3]. C [2, 7]. D [0]. At [Runway] 27.")

    done = collect(make_engine(llm=llm).query_rag("smoke"))[-1]

    assert done["invalid_citations"] == [0, 3, 7]


def test_done_has_all_fields():
    done = collect(make_engine().query_rag("smoke"))[-1]

    assert set(done) == {"type", "refused", "confidence", "best_score", "ttft_ms",
                         "total_latency_ms", "latencies", "invalid_citations"}
    assert set(done["latencies"]) == {"search_ms", "rerank_ms", "llm_ms"}
    assert done["confidence"] == done["best_score"] == 0.5
    assert 0 <= done["ttft_ms"] <= done["total_latency_ms"]
    assert done["invalid_citations"] == []


def test_reranker_receives_the_expanded_query():
    received = []

    def scorer(query, texts):
        received.append(query)
        return [0.0] * len(texts)

    engine = RagEngine(FakeHybrid(), Reranker(scorer), CHUNKS, fake_llm())
    collect(engine.query_rag("resolution advisory"))

    assert received == ["resolution advisory RA"]


def test_filters_are_not_supported_yet():
    with pytest.raises(NotImplementedError, match="4 bis"):
        collect(make_engine().query_rag("smoke", filters={"acn": "1"}))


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
