"""Tests hermetiques : Qdrant en memoire et faux embeddings (pas de reseau, pas de modele)."""

import pytest

pytest.importorskip("qdrant_client")

from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.http import models as qm  # noqa: E402

from ingestion.index_qdrant import ensure_collection, index_chunks, point_id  # noqa: E402

DIM = 4


def fake_embed(texts):
    return [[float(len(t) % 7 + 1), 1.0, float(i % 3), 0.5] for i, t in enumerate(texts)]


def make_chunks(n):
    return [{"chunk_id": f"asrs-{i}-0", "text": f"fake chunk {i}",
             "metadata": {"acn": str(i), "source": "ASRS", "date": "2021-06",
                          "aircraft": "A320", "flight_phase": "Cruise" if i % 2 else "Taxi",
                          "anomaly": [], "chunk_index": 0, "sha256": "x",
                          "ingested_at": "2026-01-10T10:00:00Z"}} for i in range(n)]


@pytest.fixture
def client():
    return QdrantClient(":memory:")


def test_point_id_is_stable():
    assert point_id("asrs-1-0") == point_id("asrs-1-0")
    assert point_id("asrs-1-0") != point_id("asrs-1-1")


def test_rerun_does_not_create_duplicates(client):
    assert ensure_collection(client, "t", size=DIM) is True
    assert ensure_collection(client, "t", size=DIM) is False
    assert index_chunks(client, "t", make_chunks(150), fake_embed, batch_size=64) == 150
    index_chunks(client, "t", make_chunks(150), fake_embed, batch_size=64)
    assert client.count("t", exact=True).count == 150


def test_payload_is_flat_and_filterable(client):
    ensure_collection(client, "t", size=DIM)
    index_chunks(client, "t", make_chunks(10), fake_embed)
    points, _ = client.scroll("t", limit=100, scroll_filter=qm.Filter(must=[
        qm.FieldCondition(key="flight_phase", match=qm.MatchValue(value="Cruise"))]))
    assert len(points) == 5
    p = points[0].payload
    assert p["text"].startswith("fake chunk") and p["source"] == "ASRS" and "chunk_id" in p
