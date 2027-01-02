import asyncio

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.services.bm25 import BM25Index
from app.services.filters import matches, resolve_filters
from app.services.hybrid import HybridSearch
from app.services.rag_engine import REFUSAL, RagEngine
from app.services.reranker import Reranker
from app.services.semantic import DenseSearch

METADATAS = {
    "c1": {"flight_phase": "Cruise; Final Approach", "aircraft": "B737-800", "date": "2021-01"},
    "c2": {"flight_phase": "Final Approach", "aircraft": "A320", "date": "2022-06"},
    "c3": {"flight_phase": ["Taxi", "Parked"], "aircraft": ["B737-700", "A319"], "date": "2020-12"},
    "c4": {
        "flight_phase": "Initial Approach",
        "aircraft": "Light Transport; Low Wing; 2 Turbojet Eng",
        "date": None,
    },
    "c5": {},
}
CHUNKS = [
    {"chunk_id": name, "text": "smoke in the cabin", "metadata": metadata}
    for name, metadata in METADATAS.items()
]


def found(filters):
    allowed = resolve_filters(filters, METADATAS.values())
    return [name for name, metadata in METADATAS.items() if matches(metadata, allowed)]


@pytest.fixture
def client():
    client = QdrantClient(":memory:")
    client.create_collection(
        "aerosafe_chunks",
        vectors_config=qm.VectorParams(size=2, distance=qm.Distance.COSINE),
    )
    # Payload a plat, comme dans ingestion/index_qdrant.py
    client.upsert(
        "aerosafe_chunks",
        points=[
            qm.PointStruct(
                id=i, vector=[1.0, i / 10], payload={"chunk_id": c["chunk_id"], **c["metadata"]}
            )
            for i, c in enumerate(CHUNKS)
        ],
    )
    yield client
    client.close()


def embed(texts):
    return [[1.0, 0.0] for _ in texts]


@pytest.mark.parametrize(
    "phase, expected",
    [
        ("Final Approach", ["c1", "c2"]),  # valeur multiple separee par ";"
        ("final approach", ["c1", "c2"]),
        ("cruise", ["c1"]),
        ("parked", ["c3"]),  # liste
        ("Approach", []),  # egalite, pas "contient"
    ],
)
def test_flight_phase(phase, expected):
    assert found({"flight_phase": phase}) == expected


@pytest.mark.parametrize(
    "aircraft, expected",
    [
        ("B737", ["c1", "c3"]),  # texte et liste
        ("b737-8", ["c1"]),
        ("a3", ["c2", "c3"]),
        ("Transport; Low Wing", ["c4"]),  # pas de decoupage sur ";"
    ],
)
def test_aircraft(aircraft, expected):
    assert found({"aircraft": aircraft}) == expected


@pytest.mark.parametrize(
    "filters, expected",
    [
        ({"year_min": 2021}, ["c1", "c2"]),
        ({"year_max": 2021}, ["c1", "c3"]),
        ({"year_min": 2021, "year_max": 2021}, ["c1"]),
        ({"year_min": 2030}, []),
    ],
)
def test_years_exclude_missing_dates(filters, expected):
    assert found(filters) == expected


def test_all_fields_must_match():
    assert found({"flight_phase": "final approach", "aircraft": "b737"}) == ["c1"]


def test_allowed_holds_the_values_found_in_the_data():
    filters = {"flight_phase": "final approach", "aircraft": "b737", "year_max": 2021}

    assert resolve_filters(filters, METADATAS.values()) == {
        "flight_phase": {"Cruise; Final Approach", "Final Approach"},
        "aircraft": {"B737-800", "B737-700"},
        "date": {"2021-01", "2020-12"},
    }


def test_none_values_are_ignored():
    filters = dict.fromkeys(["flight_phase", "aircraft", "year_min", "year_max"])

    assert resolve_filters(filters, METADATAS.values()) == {}


@pytest.mark.parametrize(
    "filters, message",
    [
        ({"phase": "Cruise"}, "Filtre inconnu : phase"),
        ({"year_min": 2022, "year_max": 2021}, "year_min"),
    ],
)
def test_invalid_filters(filters, message):
    with pytest.raises(ValueError, match=message):
        resolve_filters(filters, METADATAS.values())


@pytest.mark.parametrize("key", ["flight_phase", "aircraft"])
@pytest.mark.parametrize("value", [737, 1.5, True, ["Cruise"], b"Cruise"])
def test_text_filters_must_be_text(key, value):
    with pytest.raises(ValueError, match=f"{key} doit etre un texte"):
        resolve_filters({key: value}, METADATAS.values())


@pytest.mark.parametrize("key", ["year_min", "year_max"])
@pytest.mark.parametrize("value", ["2021", 2021.0, True, False, [2021]])
def test_year_filters_must_be_integers(key, value):
    with pytest.raises(ValueError, match=f"{key} doit etre un entier"):
        resolve_filters({key: value}, METADATAS.values())


@pytest.mark.parametrize("key", ["flight_phase", "aircraft", "year_min", "year_max"])
@pytest.mark.parametrize("value", ["", "   ", "\t\n"])
def test_blank_text_means_no_filter(key, value):
    assert resolve_filters({key: value}, METADATAS.values()) == {}


def test_blank_text_keeps_the_other_filters():
    assert found({"flight_phase": "  ", "aircraft": "b737"}) == ["c1", "c3"]


@pytest.mark.parametrize(
    "filters",
    [
        {"flight_phase": "final approach"},
        {"flight_phase": "taxi"},
        {"aircraft": "b737"},
        {"year_min": 2021},
        {"aircraft": "a3", "year_max": 2020},
        {"aircraft": "concorde"},
    ],
)
def test_bm25_and_dense_allow_the_same_chunks(client, filters):
    allowed = resolve_filters(filters, METADATAS.values())

    bm25 = BM25Index(CHUNKS).search("smoke", allowed=allowed)
    dense = DenseSearch(client, embed).search("smoke", allowed=allowed)

    assert sorted(bm25) == sorted(dense) == found(filters)


class ForbiddenLLM(GenericFakeChatModel):
    def _stream(self, *args, **kwargs):
        raise AssertionError("le LLM ne doit pas etre appele")


def test_no_result_gives_a_refusal_without_the_llm(client):
    hybrid = HybridSearch(DenseSearch(client, embed), BM25Index(CHUNKS))
    engine = RagEngine(
        hybrid,
        Reranker(lambda query, texts: [0.0] * len(texts)),
        {c["chunk_id"]: c for c in CHUNKS},
        ForbiddenLLM(messages=iter([])),
    )

    async def run():
        events = engine.query_rag("smoke", filters={"aircraft": "concorde"})
        return [event async for event in events]

    events = asyncio.run(run())

    assert events[2]["citations"] == []
    assert events[3]["content"] == REFUSAL
    assert events[-1]["refused"] is True
