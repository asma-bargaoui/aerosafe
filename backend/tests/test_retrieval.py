import asyncio
import threading

import pytest

from app.services.retrieval import HybridSearch


class FakeSearch:
    """Fausse recherche : rend une liste fixe et retient les appels."""

    def __init__(self, results, barrier=None):
        self.results = results
        self.barrier = barrier
        self.calls = []
        self.allowed = []

    def search(self, query, top_k=20, allowed=None):
        self.calls.append((query, top_k))
        self.allowed.append(allowed)
        if self.barrier:
            self.barrier.wait()  # attend que l'autre recherche arrive aussi
        return self.results[:top_k]


def run(hybrid, query, **options):
    return asyncio.run(hybrid.search(query, **options))


def test_results_are_fused():
    hybrid = HybridSearch(FakeSearch(["a", "b"]), FakeSearch(["c", "b"]))

    # b est dans les deux listes ; a et c sont a egalite, donc tries par chunk_id
    assert run(hybrid, "tcas") == ["b", "a", "c"]


def test_top_k_limits_results():
    hybrid = HybridSearch(FakeSearch(["a", "b"]), FakeSearch(["c", "b"]))

    assert run(hybrid, "tcas", top_k=2) == ["b", "a"]


def test_candidates_is_passed_to_both_searches():
    dense, bm25 = FakeSearch(["a"]), FakeSearch(["b"])

    run(HybridSearch(dense, bm25), "tcas", candidates=7)

    assert dense.calls == [("tcas", 7)]
    assert bm25.calls == [("tcas", 7)]


def test_only_bm25_receives_the_expanded_query():
    dense, bm25 = FakeSearch(["a"]), FakeSearch(["b"])

    run(HybridSearch(dense, bm25), "resolution advisory")

    assert dense.calls == [("resolution advisory", 20)]
    assert bm25.calls == [("resolution advisory RA", 20)]


@pytest.mark.parametrize("allowed", [None, {"aircraft": {"A320"}}])
def test_allowed_is_passed_to_both_searches(allowed):
    dense, bm25 = FakeSearch(["a"]), FakeSearch(["b"])

    run(HybridSearch(dense, bm25), "tcas", allowed=allowed)

    assert dense.allowed == bm25.allowed == [allowed]


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_gives_nothing(query):
    dense, bm25 = FakeSearch(["a"]), FakeSearch(["b"])

    assert run(HybridSearch(dense, bm25), query) == []
    assert dense.calls == bm25.calls == []


def test_searches_run_in_parallel():
    # La barriere ne s'ouvre que si 2 threads attendent en meme temps.
    # L'une apres l'autre, la premiere attendrait 5 s puis leverait une erreur.
    barrier = threading.Barrier(2, timeout=5)
    hybrid = HybridSearch(FakeSearch(["a"], barrier), FakeSearch(["b"], barrier))

    assert run(hybrid, "tcas") == ["a", "b"]
