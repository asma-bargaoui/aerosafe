"""Integration tests for FastAPI routes, SSE streaming, CORS, and error envelopes."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.exceptions import LLMError
from app.main import create_app
from app.services.rag import RAGService
from app.services.retrieval import HybridRetriever

SAMPLE_CHUNKS = [
    {
        "chunk_id": "asrs-2001-0",
        "text": "TCAS RA reported during Final Approach on a B737-800.",
        "metadata": {
            "acn": "2001",
            "date": "2021-08",
            "aircraft": "B737-800",
            "flight_phase": "Final Approach",
        },
    }
]


class StubLLM:
    def __init__(self, tokens: list[str] | None = None, exc: Exception | None = None):
        self.tokens = tokens or ["Reported ", "factors: ", "traffic alert [1]."]
        self.exc = exc

    @property
    def model_name(self) -> str:
        return "stub-llm"

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        if self.exc is not None:
            raise self.exc
        for tok in self.tokens:
            yield tok

    async def generate(self, messages: list[dict[str, str]]) -> str:
        return "".join([tok async for tok in self.stream(messages)])


@pytest.fixture(scope="module")
def test_settings() -> Settings:
    return Settings(
        _env_file=None,
        app_env="test",
        database_url="sqlite+aiosqlite:///:memory:",
        cors_origins="http://localhost:3000",
        preload_retrieval=False,
        db_auto_init=False,
    )


@pytest.fixture(scope="module")
def shared_app(test_settings: Settings):
    return create_app(test_settings)


@pytest.fixture
async def api_env(test_settings: Settings, shared_app):
    app = shared_app
    db_manager = DatabaseManager(test_settings.effective_database_url)
    await db_manager.init_models()
    retriever = HybridRetriever(chunks=SAMPLE_CHUNKS)
    llm = StubLLM()
    rag = RAGService(retriever=retriever, llm_provider=llm, refusal_threshold=0.20)

    app.state.settings = test_settings
    app.state.db_manager = db_manager
    app.state.qdrant_client = None
    app.state.retriever = retriever
    app.state.llm_provider = llm
    app.state.rag_service = rag

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client, app, db_manager

    await db_manager.close()


async def test_health_endpoint_reports_components(api_env):
    client, _, _ = api_env
    resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["service"] == "AeroSafe AI API"
    assert body["components"]["database"]["status"] == "ok"
    assert body["components"]["retrieval"]["bm25_chunks"] == 1
    assert body["components"]["llm"]["status"] == "unconfigured"
    assert "X-Request-ID" in resp.headers


async def test_cors_allows_configured_origin_and_blocks_unknown(api_env):
    client, _, _ = api_env
    ok = await client.options(
        "/api/v1/chat/stream",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"

    blocked = await client.options(
        "/api/v1/chat/stream",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert blocked.headers.get("access-control-allow-origin") is None


@pytest.mark.parametrize(
    "payload",
    [
        {"prompt": ""},
        {"prompt": "hi"},
        {"prompt": "Valid prompt", "extra_field": "forbidden"},
        {"prompt": "Valid prompt", "top_k": 50},
        {"prompt": "Valid prompt", "filters": {"year_min": 2022, "year_max": 2020}},
    ],
)
async def test_chat_stream_validation_returns_422(api_env, payload):
    client, _, _ = api_env
    resp = await client.post("/api/v1/chat/stream", json=payload)
    assert resp.status_code == 422
    body = resp.json()
    assert body["error"]["code"] == "validation_error"


async def test_chat_stream_sse_events_and_persistence(api_env):
    client, _, _ = api_env
    session_id = str(uuid4())

    async with client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={"prompt": "TCAS RA approach", "session_id": session_id, "top_k": 3},
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        events = [
            json.loads(line[5:].strip())
            async for line in resp.aiter_lines()
            if line.startswith("data:")
        ]

    types = [e["type"] for e in events]
    assert types[0] == "status"
    assert types[1] == "sources"
    assert types[-1] == "done"
    assert "token" in types

    done = events[-1]
    assert done["session_id"] == session_id
    assert done["query_id"] >= 1
    assert done["refused"] is False

    # Persisted into /api/v1/history
    hist = await client.get(f"/api/v1/history?session_id={session_id}")
    assert hist.status_code == 200
    data = hist.json()
    assert data["total"] == 1
    assert data["items"][0]["prompt"] == "TCAS RA approach"
    assert data["items"][0]["cited_chunks"][0]["chunk_id"] == "asrs-2001-0"


async def test_chat_stream_emits_structured_error_event_on_llm_failure(api_env):
    client, app, _ = api_env
    app.state.rag_service = RAGService(
        retriever=app.state.retriever,
        llm_provider=StubLLM(exc=LLMError("Provider timeout", code="llm_timeout")),
        refusal_threshold=0.10,
    )

    async with client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={"prompt": "TCAS RA approach"},
    ) as resp:
        assert resp.status_code == 200
        events = [
            json.loads(line[5:].strip())
            async for line in resp.aiter_lines()
            if line.startswith("data:")
        ]

    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "llm_timeout"
    assert events[-1]["status_code"] == 503


async def test_chat_sync_and_feedback_flow(api_env):
    client, _, _ = api_env

    resp = await client.post("/api/v1/chat/sync", json={"prompt": "TCAS RA approach"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Reported factors: traffic alert [1]."
    assert body["query_id"] is not None
    query_id = body["query_id"]

    # Submit feedback
    fb_resp = await client.post(
        "/api/v1/feedback",
        json={"query_id": query_id, "useful": True, "comment": "Accurate source"},
    )
    assert fb_resp.status_code == 201
    fb_data = fb_resp.json()
    assert fb_data["query_id"] == query_id
    assert fb_data["useful"] is True

    # Read feedback
    list_fb = await client.get(f"/api/v1/feedback/{query_id}")
    assert list_fb.status_code == 200
    assert len(list_fb.json()) == 1

    # Missing target -> 404
    missing_fb = await client.post("/api/v1/feedback", json={"query_id": 99999, "useful": False})
    assert missing_fb.status_code == 404

    # No target -> 422
    bad_fb = await client.post("/api/v1/feedback", json={"useful": True})
    assert bad_fb.status_code == 422


async def test_conversations_crud_and_not_found(api_env):
    client, _, _ = api_env

    created = await client.post("/api/v1/conversations", json={"title": "Safety audit"})
    assert created.status_code == 201
    conv_id = created.json()["id"]

    msg_resp = await client.post(
        f"/api/v1/conversations/{conv_id}/messages",
        json={"role": "user", "content": "Review approach alerts"},
    )
    assert msg_resp.status_code == 201

    detail = await client.get(f"/api/v1/conversations/{conv_id}")
    assert detail.status_code == 200
    assert len(detail.json()["messages"]) == 1

    listing = await client.get("/api/v1/conversations")
    assert listing.status_code == 200
    assert listing.json()["total"] >= 1

    deleted = await client.delete(f"/api/v1/conversations/{conv_id}")
    assert deleted.status_code == 204

    not_found = await client.get(f"/api/v1/conversations/{conv_id}")
    assert not_found.status_code == 404
    assert not_found.json()["error"]["code"] == "not_found"


async def test_chat_stream_sse_headers_and_utf8(api_env):
    client, app, _ = api_env
    app.state.rag_service = RAGService(
        retriever=app.state.retriever,
        llm_provider=StubLLM(tokens=["Facteur rapporté : ", "alerte TCAS [1]."]),
        refusal_threshold=0.10,
    )

    async with client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={"prompt": "TCAS RA approach"},
    ) as resp:
        assert resp.status_code == 200
        cache_control = resp.headers.get("cache-control", "")
        assert "no-cache" in cache_control or "no-store" in cache_control
        assert resp.headers.get("x-accel-buffering") == "no"
        events = [
            json.loads(line[5:].strip())
            async for line in resp.aiter_lines()
            if line.startswith("data:")
        ]

    tokens = "".join(e["content"] for e in events if e["type"] == "token")
    assert "Facteur rapporté" in tokens


async def test_chat_stream_handles_value_error_and_unexpected_exception(api_env):
    client, app, _ = api_env

    app.state.rag_service = RAGService(
        retriever=app.state.retriever,
        llm_provider=StubLLM(exc=ValueError("invalid filter value")),
        refusal_threshold=0.10,
    )
    async with client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={"prompt": "TCAS RA approach"},
    ) as resp:
        events = [
            json.loads(line[5:].strip())
            async for line in resp.aiter_lines()
            if line.startswith("data:")
        ]
    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "validation_error"
    assert events[-1]["status_code"] == 422

    app.state.rag_service = RAGService(
        retriever=app.state.retriever,
        llm_provider=StubLLM(exc=RuntimeError("secret internal trace")),
        refusal_threshold=0.10,
    )
    async with client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={"prompt": "TCAS RA approach"},
    ) as resp:
        events = [
            json.loads(line[5:].strip())
            async for line in resp.aiter_lines()
            if line.startswith("data:")
        ]
    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "internal_error"
    assert events[-1]["status_code"] == 500
    assert "secret internal trace" not in json.dumps(events[-1])


async def test_chat_stream_stops_on_client_disconnect(api_env):
    from unittest.mock import AsyncMock

    from app.api.chat import event_stream
    from app.schemas.chat import QueryRequest

    _, app, db_manager = api_env
    fake_request = AsyncMock()
    # First event allowed, disconnect detected immediately after.
    fake_request.is_disconnected = AsyncMock(side_effect=[False, True])

    emitted = [
        ev
        async for ev in event_stream(
            QueryRequest(prompt="TCAS RA approach"),
            rag_service=app.state.rag_service,
            db_manager=db_manager,
            request=fake_request,
        )
    ]
    assert len(emitted) == 1
    assert json.loads(emitted[0]["data"])["type"] == "status"


async def test_chat_stream_survives_database_persistence_failure(api_env):
    from unittest.mock import MagicMock

    client, app, _ = api_env
    broken_db = MagicMock()
    broken_db.session_factory.side_effect = RuntimeError("db temporarily down")
    app.state.db_manager = broken_db

    async with client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={"prompt": "TCAS RA approach"},
    ) as resp:
        assert resp.status_code == 200
        events = [
            json.loads(line[5:].strip())
            async for line in resp.aiter_lines()
            if line.startswith("data:")
        ]

    assert events[-1]["type"] == "done"
    assert "query_id" not in events[-1]


async def test_chat_sync_returns_503_on_llm_error(api_env):
    client, app, _ = api_env
    app.state.rag_service = RAGService(
        retriever=app.state.retriever,
        llm_provider=StubLLM(exc=LLMError("Quota exceeded", code="llm_rate_limited")),
        refusal_threshold=0.10,
    )

    resp = await client.post("/api/v1/chat/sync", json={"prompt": "TCAS RA approach"})
    assert resp.status_code == 503
    body = resp.json()
    assert body["error"]["code"] == "llm_rate_limited"
    assert "Traceback" not in resp.text


async def test_feedback_by_message_id(api_env):
    client, _, _ = api_env

    conv = await client.post("/api/v1/conversations", json={"title": "Feedback check"})
    conv_id = conv.json()["id"]
    msg = await client.post(
        f"/api/v1/conversations/{conv_id}/messages",
        json={"role": "assistant", "content": "Reported factors [1]."},
    )
    message_id = msg.json()["id"]

    fb = await client.post(
        "/api/v1/feedback",
        json={"message_id": message_id, "useful": False, "comment": "Needs more detail"},
    )
    assert fb.status_code == 201
    assert fb.json()["message_id"] == message_id
    assert fb.json()["query_id"] is None
    assert fb.json()["useful"] is False
