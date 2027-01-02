"""Le moteur M2 branche dans la vraie API M4, avec de faux modeles et sans reseau."""

import json

import httpx
import openai
import pytest
from httpx import ASGITransport, AsyncClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from qdrant_client.http.exceptions import ResponseHandlingException

from app import main
from app.core.config import Settings
from app.core.exceptions import LLMError, VectorStoreError
from app.services import rag_service
from app.services.rag import RAGService
from app.services.rag_engine import REFUSAL, RagEngine
from app.services.rag_service import RagEngineService, build_rag_service
from app.services.reranker import Reranker

CHUNKS = {"asrs-1-0": {"chunk_id": "asrs-1-0", "text": "Fumes.", "metadata": {"acn": "1"}}}


class FakeHybrid:
    def __init__(self, error=None):
        self.error = error

    async def search(self, query, top_k=20, candidates=20, allowed=None):
        if self.error:
            raise self.error
        return list(CHUNKS)


class FailingEngine:
    def __init__(self, error):
        self.error = error

    async def query_rag(self, query, filters=None, top_k=5):
        yield {"type": "status", "message": "..."}
        raise self.error


def make_engine(score=3.0, error=None):
    return RagEngine(
        FakeHybrid(error),
        Reranker(lambda query, texts: [score] * len(texts)),
        CHUNKS,
        GenericFakeChatModel(messages=iter([AIMessage(content="Fumes were reported [1].")])),
    )


@pytest.fixture
def settings(tmp_path):
    path = tmp_path / "chunks.jsonl"
    path.write_text(json.dumps(CHUNKS["asrs-1-0"]), encoding="utf-8")
    return Settings(
        _env_file=None,
        app_env="test",
        database_url="sqlite+aiosqlite:///:memory:",
        chunks_path=path,
        llm_base_url="http://llm.test/v1",
        llm_api_key="test",
        llm_model="test-model",
    )


@pytest.fixture
def no_models(monkeypatch):
    """Aucun telechargement : les deux constructeurs d'embedder sont faux."""
    monkeypatch.setattr(main, "build_fastembed_embedder", lambda **_: lambda texts: [[0.0]])


async def post(app, path):
    transport = ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=transport, base_url="http://test") as client,
    ):
        health = (await client.get("/health")).json()
        return await client.post(path, json={"prompt": "strange odor"}), health


@pytest.fixture
def app(settings, no_models, monkeypatch):
    async def fake_build(cfg, client):
        return RagEngineService(make_engine(), cfg.llm_model)

    monkeypatch.setattr(main, "build_rag_service", fake_build)
    return main.create_app(settings)


async def test_stream_uses_the_m2_engine(app):
    response, health = await post(app, "/api/v1/chat/stream")

    lines = [line for line in response.text.splitlines() if line.startswith("data:")]
    events = [json.loads(line[5:]) for line in lines]
    assert [e["type"] for e in events[:3]] == ["status", "status", "sources"]
    assert "".join(e["content"] for e in events if e["type"] == "token").endswith("[1].")
    assert events[-1]["type"] == "done"
    assert events[-1]["model"] == "test-model"
    assert "rerank_ms" in events[-1]["latencies"]
    assert health["components"]["retrieval"]["engine"] == "RagEngineService"


async def test_sync_returns_the_complete_answer(app):
    response, _ = await post(app, "/api/v1/chat/sync")

    body = response.json()
    assert response.status_code == 200
    assert body["answer"] == "Fumes were reported [1]."
    assert body["citations"][0]["chunk_id"] == "asrs-1-0"
    assert body["refused"] is False


async def test_api_falls_back_when_the_engine_cannot_start(settings, no_models, monkeypatch):
    async def broken(cfg, client):
        raise FileNotFoundError("chunks")

    monkeypatch.setattr(main, "build_rag_service", broken)
    app = main.create_app(settings)
    async with app.router.lifespan_context(app):
        assert isinstance(app.state.rag_service, RAGService)


async def test_refusal_goes_through():
    result = await RagEngineService(make_engine(score=-9.0)).answer("cake")

    assert result["refused"] is True
    assert result["answer"] == REFUSAL
    assert result["citations"] == []


REQUEST = httpx.Request("POST", "http://llm.test")


@pytest.mark.parametrize(
    ("error", "expected", "code"),
    [
        (
            openai.RateLimitError("429", response=httpx.Response(429, request=REQUEST), body=None),
            LLMError,
            "llm_rate_limited",
        ),
        (openai.APITimeoutError(REQUEST), LLMError, "llm_timeout"),
        (openai.APIConnectionError(request=REQUEST), LLMError, "llm_api_error"),
        (
            ResponseHandlingException(OSError("down")),
            VectorStoreError,
            "vector_store_unavailable",
        ),
    ],
)
async def test_errors_are_translated_for_the_api(error, expected, code):
    with pytest.raises(expected) as caught:
        await RagEngineService(FailingEngine(error)).answer("odor")

    assert caught.value.code == code


@pytest.mark.parametrize("error", [None, OSError("qdrant not ready")])
async def test_build_rag_service_uses_the_api_settings(settings, monkeypatch, error):
    seen = {}

    def fake_engine(client, chunks_path, llm, **options):
        seen.update(options, llm=llm, path=chunks_path)
        return make_engine(error=error)

    monkeypatch.setattr(rag_service, "build_engine", fake_engine)
    service = await build_rag_service(settings, client=None)

    assert service.model == "test-model"
    assert seen["llm"].model_name == "test-model"
    assert seen["path"] == settings.chunks_path
    assert seen["collection"] == settings.qdrant_collection
    assert seen["threshold"] == settings.refusal_threshold
