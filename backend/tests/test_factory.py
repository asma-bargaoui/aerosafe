import ast
import asyncio
import json
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.services import factory
from app.services.semantic import EMBEDDING_MODEL

ROOT = Path(__file__).parents[2]
CHUNKS = [
    {"chunk_id": "c1", "text": "smoke in the cabin", "metadata": {"acn": "1"}},
    {"chunk_id": "c2", "text": "bird strike on takeoff", "metadata": {"acn": "2"}},
]


def fake_embed(texts):
    return [[1.0, 0.0] for _ in texts]


def fake_scorer(query, texts):
    return [5.0 if "smoke" in text else -5.0 for text in texts]


def fake_llm():
    return GenericFakeChatModel(messages=iter([AIMessage(content="Reported smoke [1].")]))


@pytest.fixture
def chunks_path(tmp_path):
    path = tmp_path / "chunks.jsonl"
    path.write_text("".join(json.dumps(c) + "\n" for c in CHUNKS), encoding="utf-8")
    return path


@pytest.fixture
def client():
    client = QdrantClient(":memory:")
    client.create_collection(
        "aerosafe_chunks",
        vectors_config=qm.VectorParams(size=2, distance=qm.Distance.COSINE),
    )
    client.upsert(
        "aerosafe_chunks",
        points=[
            qm.PointStruct(id=i, vector=[1.0, float(i)], payload={"chunk_id": c["chunk_id"]})
            for i, c in enumerate(CHUNKS)
        ],
    )
    yield client
    client.close()


def test_settings_are_applied(client, chunks_path):
    llm = fake_llm()

    engine = factory.build_engine(client, chunks_path, llm, fake_embed, fake_scorer)

    assert engine.candidates == 20
    assert engine.threshold == 0.30
    assert engine.min_score == 0.05
    assert engine.max_per_report == 2
    assert engine.reranker.max_chars == 800
    assert engine.hybrid.dense.collection == "aerosafe_chunks"
    assert engine.llm is llm
    assert engine.hybrid.dense.embed is fake_embed
    assert engine.reranker.scorer is fake_scorer
    assert list(engine.chunks_by_id) == ["c1", "c2"]


def test_missing_pieces_are_built(client, chunks_path, monkeypatch):
    llm = fake_llm()
    monkeypatch.setattr(factory, "build_llm", lambda: llm)
    monkeypatch.setattr(factory, "fastembed_embedder", lambda: fake_embed)
    monkeypatch.setattr(factory, "fastembed_scorer", lambda: fake_scorer)

    engine = factory.build_engine(client, chunks_path)

    assert engine.llm is llm
    assert engine.hybrid.dense.embed is fake_embed
    assert engine.reranker.scorer is fake_scorer


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="introuvable"):
        factory.load_chunks(tmp_path / "absent.jsonl")


@pytest.mark.parametrize("content", ["", "\n\n"])
def test_empty_file(tmp_path, content):
    path = tmp_path / "chunks.jsonl"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="vide"):
        factory.load_chunks(path)


def test_question_from_start_to_end(client, chunks_path):
    engine = factory.build_engine(client, chunks_path, fake_llm(), fake_embed, fake_scorer)

    async def run():
        return [event async for event in engine.query_rag("smoke")]

    events = asyncio.run(run())

    assert events[2]["citations"][0]["chunk_id"] == "c1"
    answer = "".join(e["content"] for e in events if e["type"] == "token")
    assert answer == "Reported smoke [1]."
    assert events[-1]["refused"] is False
    assert events[-1]["invalid_citations"] == []
    assert client.count("aerosafe_chunks").count == 2  # le client reste ouvert


def test_app_never_imports_ingestion():
    files = list((ROOT / "backend" / "app").rglob("*.py"))
    assert files

    for path in files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            assert all(n.split(".")[0] != "ingestion" for n in names), path


def test_embedding_model_is_the_same_as_ingestion():
    source = (ROOT / "ingestion" / "chunk.py").read_text(encoding="utf-8")

    assert f'EMBEDDING_MODEL = "{EMBEDDING_MODEL}"' in source
