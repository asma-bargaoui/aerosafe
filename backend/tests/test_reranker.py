import copy
import sys
from types import ModuleType

import pytest

from app.services.reranker import Reranker, fastembed_scorer, sigmoid

CHUNKS = [
    {"chunk_id": "c1", "text": "bird strike"},
    {"chunk_id": "c2", "text": "traffic alert"},
    {"chunk_id": "c3", "text": "runway incursion"},
]
RAW = {"bird strike": -4.0, "traffic alert": 7.5, "runway incursion": 0.0}


def fake_scorer(query, texts):
    return [RAW[text] for text in texts]


def test_sorted_from_best_to_worst():
    result = Reranker(fake_scorer).rerank("tcas", CHUNKS)

    assert [c["chunk_id"] for c in result] == ["c2", "c3", "c1"]


def test_top_k_limits_results():
    result = Reranker(fake_scorer).rerank("tcas", CHUNKS, top_k=1)

    assert [c["chunk_id"] for c in result] == ["c2"]


def test_scores_are_between_0_and_1():
    result = Reranker(fake_scorer).rerank("tcas", CHUNKS)

    assert all(0 <= c["score"] <= 1 for c in result)
    assert result[1]["score"] == 0.5  # sigmoid(0)


def test_sigmoid_handles_huge_numbers():
    assert sigmoid(1e6) == 1.0
    assert sigmoid(-1e6) == 0.0


def test_tie_is_sorted_by_chunk_id():
    chunks = [{"chunk_id": "b", "text": "x"}, {"chunk_id": "a", "text": "x"}]

    result = Reranker(lambda query, texts: [1.0, 1.0]).rerank("tcas", chunks)

    assert [c["chunk_id"] for c in result] == ["a", "b"]


@pytest.mark.parametrize("query, chunks", [("", CHUNKS), ("  ", CHUNKS), ("tcas", [])])
def test_nothing_to_rerank(query, chunks):
    def forbidden_scorer(query, texts):
        raise AssertionError("le scorer ne doit pas etre appele")

    assert Reranker(forbidden_scorer).rerank(query, chunks) == []


def test_original_chunks_are_not_modified():
    before = copy.deepcopy(CHUNKS)

    Reranker(fake_scorer).rerank("tcas", CHUNKS)

    assert CHUNKS == before


@pytest.mark.parametrize("max_chars, expected", [(None, "abcdefgh"), (3, "abc"), (100, "abcdefgh")])
def test_max_chars_limits_only_what_the_scorer_reads(max_chars, expected):
    received = []

    def spy_scorer(query, texts):
        received.extend(texts)
        return [0.0 for _ in texts]

    chunks = [{"chunk_id": "a", "text": "abcdefgh"}]
    result = Reranker(spy_scorer, max_chars=max_chars).rerank("tcas", chunks)

    assert received == [expected]
    assert result[0]["text"] == "abcdefgh"


def test_fastembed_scorer_uses_the_cross_encoder(monkeypatch):
    models, calls = [], []

    class FakeCrossEncoder:
        def __init__(self, model_name):
            models.append(model_name)

        def rerank(self, query, texts):
            calls.append((query, texts))
            return (i for i in range(len(texts)))  # un generateur, comme FastEmbed

    # Faux module : FastEmbed n'est pas importe, rien n'est telecharge
    fake_module = ModuleType("fastembed.rerank.cross_encoder")
    fake_module.TextCrossEncoder = FakeCrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", fake_module)

    scorer = fastembed_scorer("fake-model")
    scores = scorer("tcas", ["a", "b"])
    scorer("tcas", ["c"])

    assert scores == [0.0, 1.0]
    assert all(type(score) is float for score in scores)
    assert models == ["fake-model"]  # le modele est charge une seule fois
    assert calls == [("tcas", ["a", "b"]), ("tcas", ["c"])]
