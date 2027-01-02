import json

import pytest

from app.services.bm25 import BM25Index, tokenize
from app.services.fusion import rrf

CHUNKS = [
    {"chunk_id": "c1", "text": "TCAS RA during approach, we climbed."},
    {"chunk_id": "c2", "text": "Bird strike on takeoff."},
    {"chunk_id": "c3", "text": "TCAS traffic alert in cruise."},
    {"chunk_id": "c4", "text": "Runway incursion while taxiing."},
    {"chunk_id": "c5", "text": "Smoke in the cabin, we diverted."},
]


@pytest.fixture
def index():
    return BM25Index(CHUNKS)


def test_tokenize_splits_on_punctuation():
    assert tokenize("B737-800 TCAS RA!") == ["b737", "800", "tcas", "ra"]


def test_exact_acronym_finds_only_matching_chunks(index):
    assert sorted(index.search("TCAS")) == ["c1", "c3"]


def test_case_is_ignored(index):
    assert index.search("tcas ra") == index.search("TCAS RA")
    assert index.search("tcas ra")[0] == "c1"


@pytest.mark.parametrize("query", ["helicopter", "", "   ", "?!"])
def test_unknown_or_empty_query_gives_nothing(index, query):
    assert index.search(query) == []


def test_top_k_limits_results(index):
    assert index.search("TCAS RA", top_k=1) == ["c1"]


def test_tie_is_sorted_by_chunk_id():
    index = BM25Index(
        [
            {"chunk_id": "b", "text": "engine fire"},
            {"chunk_id": "a", "text": "engine fire"},
        ]
    )

    assert index.search("fire") == ["a", "b"]


def test_no_chunks_gives_nothing():
    assert BM25Index([]).search("TCAS") == []


def test_from_jsonl_reads_utf8(tmp_path):
    path = tmp_path / "chunks.jsonl"
    line = json.dumps({"chunk_id": "c1", "text": "Alerte détectée"}, ensure_ascii=False)
    path.write_text(line + "\n\n", encoding="utf-8")

    assert BM25Index.from_jsonl(path).search("détectée") == ["c1"]


def test_filter_is_applied_before_top_k():
    index = BM25Index(
        [
            {"chunk_id": "a", "text": "engine fire", "metadata": {"aircraft": "A320"}},
            {"chunk_id": "b", "text": "engine fire", "metadata": {"aircraft": "B737-800"}},
        ]
    )

    assert index.search("fire", top_k=1, allowed={"aircraft": {"B737-800"}}) == ["b"]


def test_empty_set_of_allowed_values_gives_nothing(index):
    assert index.search("TCAS", allowed={"aircraft": set()}) == []


def test_results_work_with_rrf(index):
    fused = rrf([index.search("TCAS RA"), index.search("approach")])

    assert fused[0][0] == "c1"
