"""Tests for DenseSearch error/score handling and HybridRetriever."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from qdrant_client.http.exceptions import UnexpectedResponse

from app.core.exceptions import VectorStoreError
from app.services.dense import DenseSearch, check_qdrant_health
from app.services.retrieval import HybridRetriever, load_chunks_jsonl

SAMPLE_CHUNKS = [
    {
        "chunk_id": "asrs-1001-0",
        "text": "TCAS RA triggered during final approach in a B737-800; crew climbed.",
        "metadata": {
            "acn": "1001",
            "date": "2021-06",
            "aircraft": "B737-800",
            "flight_phase": "Final Approach",
            "anomaly": ["Conflict NMAC"],
            "sha256": "abc123",
            "ingested_at": "2026-01-01T00:00:00Z",
        },
    },
    {
        "chunk_id": "asrs-1002-0",
        "text": "Bird strike during takeoff roll on an A320 aircraft.",
        "metadata": {
            "acn": "1002",
            "date": "2022-03",
            "aircraft": "A320",
            "flight_phase": "Takeoff",
            "anomaly": ["Bird Strike"],
            "sha256": "def456",
            "ingested_at": "2026-01-01T00:00:00Z",
        },
    },
    {
        "chunk_id": "asrs-1003-0",
        "text": "Traffic alert and TCAS climb advisory in cruise phase.",
        "metadata": {
            "acn": "1003",
            "date": "2022-09",
            "aircraft": "B737 MAX",
            "flight_phase": "Cruise",
            "anomaly": ["Conflict Airborne Conflict"],
            "sha256": "ghi789",
            "ingested_at": "2026-01-01T00:00:00Z",
        },
    },
]

VECTORS = {
    "asrs-1001-0": [1.0, 0.0],
    "asrs-1002-0": [0.0, 1.0],
    "asrs-1003-0": [0.8, 0.2],
}


def _fake_embed(texts: list[str]) -> list[list[float]]:
    return [[1.0, 0.05] for _ in texts]


@pytest.fixture
def qdrant_memory():
    client = QdrantClient(":memory:")
    client.create_collection(
        "aerosafe_chunks",
        vectors_config=qm.VectorParams(size=2, distance=qm.Distance.COSINE),
    )
    points = []
    for idx, chunk in enumerate(SAMPLE_CHUNKS):
        cid = chunk["chunk_id"]
        points.append(
            qm.PointStruct(
                id=idx + 1,
                vector=VECTORS[cid],
                payload={"chunk_id": cid, "text": chunk["text"], **chunk["metadata"]},
            )
        )
    client.upsert("aerosafe_chunks", points=points)
    yield client
    client.close()


def test_dense_search_with_scores_returns_payload_and_score(qdrant_memory):
    dense = DenseSearch(qdrant_memory, _fake_embed, collection="aerosafe_chunks")
    hits = dense.search_with_scores("traffic alert", top_k=2)

    assert len(hits) == 2
    assert hits[0].chunk_id == "asrs-1001-0"
    assert hits[0].score > hits[1].score
    assert hits[0].payload["acn"] == "1001"


def test_dense_search_missing_collection_raises_vector_store_error(qdrant_memory):
    dense = DenseSearch(qdrant_memory, _fake_embed, collection="missing_collection")
    with pytest.raises(VectorStoreError, match="not available"):
        dense.search_with_scores("TCAS RA")


def test_dense_search_handles_qdrant_http_404():
    mock_client = MagicMock()
    mock_client.search.side_effect = UnexpectedResponse(
        status_code=404,
        reason_phrase="Not Found",
        content=b"Collection not found",
        headers={},
    )
    dense = DenseSearch(mock_client, _fake_embed)
    with pytest.raises(VectorStoreError, match="not available"):
        dense.search_with_scores("TCAS")


def test_dense_search_handles_connection_failure():
    mock_client = MagicMock()
    mock_client.search.side_effect = ConnectionError("refused")
    dense = DenseSearch(mock_client, _fake_embed)
    with pytest.raises(VectorStoreError, match="unavailable"):
        dense.search_with_scores("TCAS")


def test_dense_search_handles_non_positive_top_k(qdrant_memory):
    dense = DenseSearch(qdrant_memory, _fake_embed)
    assert dense.search_with_scores("TCAS", top_k=0) == []


def test_check_qdrant_health_states(qdrant_memory):
    ok = check_qdrant_health(qdrant_memory, "aerosafe_chunks")
    assert ok["status"] == "ok"
    assert ok["collection_exists"] is True
    assert ok["points_count"] == 3

    degraded = check_qdrant_health(qdrant_memory, "missing")
    assert degraded["status"] == "degraded"
    assert degraded["collection_exists"] is False

    broken = MagicMock()
    broken.get_collections.side_effect = RuntimeError("boom")
    err = check_qdrant_health(broken, "aerosafe_chunks")
    assert err["status"] == "error"


def test_hybrid_retriever_combines_bm25_and_dense_without_duplicates(qdrant_memory):
    dense = DenseSearch(qdrant_memory, _fake_embed)
    retriever = HybridRetriever(dense_search=dense, chunks=SAMPLE_CHUNKS, rrf_k=60)

    result = retriever.retrieve("TCAS RA", top_k=5)
    ids = [c.chunk_id for c in result.chunks]

    assert ids[0] == "asrs-1001-0"
    assert len(ids) == len(set(ids))
    assert result.chunks[0].bm25_rank == 1
    assert result.chunks[0].dense_rank == 1
    assert result.chunks[0].dense_score is not None
    assert result.degraded is False
    assert "total_ms" in result.latencies


def test_hybrid_retriever_filters_by_phase_aircraft_and_year(qdrant_memory):
    dense = DenseSearch(qdrant_memory, _fake_embed)
    retriever = HybridRetriever(dense_search=dense, chunks=SAMPLE_CHUNKS)

    by_phase = retriever.retrieve("TCAS", top_k=5, filters={"flight_phase": "final approach"})
    assert [c.chunk_id for c in by_phase.chunks] == ["asrs-1001-0"]

    by_aircraft = retriever.retrieve("bird", top_k=5, filters={"aircraft": "a320"})
    assert [c.chunk_id for c in by_aircraft.chunks] == ["asrs-1002-0"]

    by_year = retriever.retrieve("TCAS", top_k=5, filters={"year_min": 2022, "year_max": 2022})
    assert all(c.metadata["date"].startswith("2022") for c in by_year.chunks)


@pytest.mark.parametrize("query", ["", "   "])
def test_hybrid_retriever_empty_query(qdrant_memory, query):
    retriever = HybridRetriever(
        dense_search=DenseSearch(qdrant_memory, _fake_embed),
        chunks=SAMPLE_CHUNKS,
    )
    result = retriever.retrieve(query)
    assert result.chunks == []


def test_hybrid_retriever_falls_back_to_bm25_when_dense_fails():
    broken_client = MagicMock()
    broken_client.search.side_effect = OSError("connection refused")
    retriever = HybridRetriever(
        dense_search=DenseSearch(broken_client, _fake_embed),
        chunks=SAMPLE_CHUNKS,
    )

    result = retriever.retrieve("TCAS RA", top_k=3, allow_dense_fallback=True)
    assert result.degraded is True
    assert len(result.warnings) == 1
    assert result.chunks[0].chunk_id == "asrs-1001-0"

    with pytest.raises(VectorStoreError):
        retriever.retrieve("TCAS RA", top_k=3, allow_dense_fallback=False)


def test_load_chunks_jsonl_missing_and_valid(tmp_path):
    assert load_chunks_jsonl(tmp_path / "does_not_exist.jsonl") == []

    path = tmp_path / "chunks.jsonl"
    path.write_text(json.dumps(SAMPLE_CHUNKS[0]) + "\n\n", encoding="utf-8")
    loaded = load_chunks_jsonl(path)
    assert len(loaded) == 1
    assert loaded[0]["chunk_id"] == "asrs-1001-0"
