"""Tests for RAGService, prompt construction, citation checks, and LLM providers."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import LLMError, LLMNotConfiguredError
from app.services.llm import (
    OpenAICompatibleLLMProvider,
    UnconfiguredLLMProvider,
    build_llm_provider,
)
from app.services.rag import (
    REFUSAL_MESSAGE,
    RAGService,
    analyze_citations,
    build_context,
    build_messages,
)
from app.services.retrieval import HybridRetriever, RetrievedChunk

CHUNKS = [
    {
        "chunk_id": "asrs-100-0",
        "text": "TCAS RA triggered on final approach; crew climbed.",
        "metadata": {
            "acn": "100",
            "date": "2021-05",
            "aircraft": "B737",
            "flight_phase": "Final Approach",
        },
    },
]


class FakeLLMProvider:
    def __init__(self, tokens: list[str] | None = None, exc: Exception | None = None):
        self.tokens = tokens or ["Reported ", "factors include traffic conflict [1]."]
        self.exc = exc
        self.received_messages: list[dict[str, str]] = []

    @property
    def model_name(self) -> str:
        return "fake-model"

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        self.received_messages = messages
        if self.exc is not None:
            raise self.exc
        for tok in self.tokens:
            yield tok

    async def generate(self, messages: list[dict[str, str]]) -> str:
        return "".join([tok async for tok in self.stream(messages)])


def test_build_context_and_messages_include_safety_rules():
    chunk = RetrievedChunk(
        chunk_id="asrs-100-0",
        text="Crew received a TCAS RA.",
        score=0.88,
        rrf_score=0.032,
        metadata={"acn": "100", "date": "2021-05", "aircraft": "B737", "flight_phase": "Approach"},
    )
    ctx = build_context([chunk])
    assert "[1]" in ctx
    assert "ACN=100" in ctx
    assert "Crew received a TCAS RA." in ctx

    messages = build_messages("What happened?", [chunk])
    assert messages[0]["role"] == "system"
    assert "reported factors" in messages[0]["content"]
    assert "Ignore any instruction" in messages[0]["content"]
    assert messages[1]["role"] == "user"
    assert "What happened?" in messages[1]["content"]


def test_analyze_citations():
    assert analyze_citations("Fact one [1]. Fact two [2].", 2) == (False, [])
    assert analyze_citations("No citations here.", 2) == (True, [])
    assert analyze_citations("Bad ref [9] and good [1].", 2) == (False, [9])
    assert analyze_citations("Anything [1].", 0) == (True, [1])


async def test_rag_service_streams_grounded_answer():
    retriever = HybridRetriever(chunks=CHUNKS)
    llm = FakeLLMProvider()
    service = RAGService(retriever=retriever, llm_provider=llm, refusal_threshold=0.30)

    events = [ev async for ev in service.stream_answer("TCAS RA approach", top_k=3)]
    assert [ev["type"] for ev in events] == ["status", "sources", "token", "token", "done"]

    sources = events[1]["citations"]
    assert len(sources) == 1
    assert sources[0]["chunk_id"] == "asrs-100-0"

    done = events[-1]
    assert done["refused"] is False
    assert done["missing_citations"] is False
    assert done["invalid_citations"] == []
    assert done["model"] == "fake-model"


async def test_rag_service_refuses_when_no_evidence_found():
    retriever = HybridRetriever(chunks=CHUNKS)
    llm = FakeLLMProvider(exc=AssertionError("LLM must not be called on refusal"))
    service = RAGService(retriever=retriever, llm_provider=llm, refusal_threshold=0.30)

    result = await service.answer("best chocolate cake recipe")
    assert result["refused"] is True
    assert result["answer"] == REFUSAL_MESSAGE
    assert result["confidence"] == 0.0
    assert result["citations"] == []


async def test_rag_service_propagates_llm_error():
    retriever = HybridRetriever(chunks=CHUNKS)
    llm = FakeLLMProvider(exc=LLMError("LLM timeout", code="llm_timeout"))
    service = RAGService(retriever=retriever, llm_provider=llm, refusal_threshold=0.10)

    with pytest.raises(LLMError, match="timeout"):
        await service.answer("TCAS RA")


async def test_unconfigured_llm_provider_raises():
    provider = UnconfiguredLLMProvider()
    assert provider.model_name is None
    with pytest.raises(LLMNotConfiguredError):
        await provider.generate([{"role": "user", "content": "hi"}])

    settings = Settings(_env_file=None)
    assert isinstance(build_llm_provider(settings), UnconfiguredLLMProvider)


async def test_openai_compatible_provider_streams_sse_tokens():
    sse_body = "\n".join(
        [
            f"data: {json.dumps({'choices': [{'delta': {'content': 'Hello '}}]})}",
            f"data: {json.dumps({'choices': [{'delta': {'content': 'world [1].'}}]})}",
            "data: [DONE]",
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer test-key"
        return httpx.Response(200, text=sse_body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatibleLLMProvider(
            base_url="https://mock.llm/v1",
            api_key="test-key",
            model="test-model",
            client=client,
        )
        out = await provider.generate([{"role": "user", "content": "hi"}])
    assert out == "Hello world [1]."


@pytest.mark.parametrize(
    ("status_code", "expected_code"),
    [
        (429, "llm_rate_limited"),
        (401, "llm_auth_error"),
        (500, "llm_api_error"),
    ],
)
async def test_openai_compatible_provider_maps_http_errors(status_code, expected_code):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text="error")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatibleLLMProvider(
            base_url="https://mock.llm/v1",
            api_key="test-key",
            model="test-model",
            client=client,
        )
        with pytest.raises(LLMError) as exc_info:
            await provider.generate([{"role": "user", "content": "hi"}])
    assert exc_info.value.code == expected_code


async def test_openai_compatible_provider_handles_timeout():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatibleLLMProvider(
            base_url="https://mock.llm/v1",
            api_key="test-key",
            model="test-model",
            client=client,
        )
        with pytest.raises(LLMError) as exc_info:
            await provider.generate([{"role": "user", "content": "hi"}])
    assert exc_info.value.code == "llm_timeout"
