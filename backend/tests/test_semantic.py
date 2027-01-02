from pathlib import Path

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.services.semantic import (
    EMBEDDING_MODEL,
    QUERY_PREFIX,
    DenseSearch,
    fastembed_embedder,
)
from app.services.fusion import rrf

# Faux vecteurs : plus ils pointent dans la direction de la question, plus c'est proche
VECTORS = {"c1": [1.0, 0.0], "c2": [0.7, 0.7], "c3": [0.0, 1.0]}
QUERY_VECTOR = [1.0, 0.1]


class FakeEmbed:
    """Faux modele : retient les textes recus et rend toujours le meme vecteur."""

    def __init__(self):
        self.received = []

    def __call__(self, texts):
        self.received.extend(texts)
        return [QUERY_VECTOR for _ in texts]


@pytest.fixture
def client():
    client = QdrantClient(":memory:")
    client.create_collection(
        "aerosafe_chunks",
        vectors_config=qm.VectorParams(size=2, distance=qm.Distance.COSINE),
    )
    client.upsert("aerosafe_chunks", points=[
        qm.PointStruct(id=i, vector=vector, payload={"chunk_id": chunk_id})
        for i, (chunk_id, vector) in enumerate(reversed(VECTORS.items()))
    ])
    yield client
    client.close()


@pytest.fixture
def embed():
    return FakeEmbed()


def test_fastembed_uses_a_single_thread(monkeypatch):
    received = {}

    class FakeTextEmbedding:  # aucun modele telecharge
        def __init__(self, **options):
            received.update(options)

    monkeypatch.setattr("fastembed.TextEmbedding", FakeTextEmbedding)

    fastembed_embedder()

    assert received == {"model_name": EMBEDDING_MODEL, "threads": 1}


def test_results_go_from_closest_to_farthest(client, embed):
    assert DenseSearch(client, embed).search("traffic") == ["c1", "c2", "c3"]


def test_prefix_is_added_to_the_query(client, embed):
    DenseSearch(client, embed).search("traffic")

    assert embed.received == [QUERY_PREFIX + "traffic"]


def test_prefix_is_the_same_as_ingestion():
    source = Path(__file__).parents[2] / "ingestion" / "index_qdrant.py"

    assert f'QUERY_PREFIX = "{QUERY_PREFIX}"' in source.read_text(encoding="utf-8")


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_gives_nothing(client, embed, query):
    assert DenseSearch(client, embed).search(query) == []
    assert embed.received == []


def test_top_k_limits_results(client, embed):
    assert DenseSearch(client, embed).search("traffic", top_k=2) == ["c1", "c2"]


def test_filter_is_applied_before_top_k(client, embed):
    client.set_payload("aerosafe_chunks", payload={"aircraft": "A320"}, points=[0])

    found = DenseSearch(client, embed).search("traffic", top_k=1,
                                              allowed={"aircraft": {"A320"}})

    assert found == ["c3"]  # le point 0 est c3, le plus loin de la question


def test_empty_set_of_allowed_values_gives_nothing(client, embed):
    allowed = {"aircraft": set()}

    assert DenseSearch(client, embed).search("traffic", allowed=allowed) == []
    assert embed.received == []


@pytest.mark.parametrize("payload", [None, {}])
def test_point_without_chunk_id_gives_a_clear_error(embed, payload):
    class BrokenClient:
        def search(self, *args, **kwargs):
            return [qm.ScoredPoint(id=7, version=0, score=1.0, payload=payload)]

    with pytest.raises(ValueError, match="Point 7 .* sans chunk_id"):
        DenseSearch(BrokenClient(), embed).search("traffic")


def test_results_work_with_rrf(client, embed):
    dense = DenseSearch(client, embed).search("traffic")

    fused = rrf([dense, ["c2"]])

    assert fused[0][0] == "c2"
