"""Modular async LLM provider interface (OpenAI-compatible API)."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any, Protocol

import httpx

from app.core.config import Settings
from app.core.exceptions import LLMError, LLMNotConfiguredError

logger = logging.getLogger(__name__)


class LLMProvider(Protocol):
    """Protocol implemented by all LLM generation providers."""

    @property
    def model_name(self) -> str | None:
        """Configured model identifier, or None if unconfigured."""
        ...

    def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        """Yield generated text tokens asynchronously."""
        ...

    async def generate(self, messages: list[dict[str, str]]) -> str:
        """Generate a complete text response asynchronously."""
        ...


class UnconfiguredLLMProvider:
    """Explicit placeholder used when no LLM credentials are configured."""

    @property
    def model_name(self) -> str | None:
        return None

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        raise LLMNotConfiguredError(
            "LLM provider is not configured. Set LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL."
        )
        yield ""  # pragma: no cover

    async def generate(self, messages: list[dict[str, str]]) -> str:
        raise LLMNotConfiguredError(
            "LLM provider is not configured. Set LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL."
        )


class OpenAICompatibleLLMProvider:
    """Async client for OpenAI-compatible chat completion APIs (Groq, OpenAI, Ollama, etc.)."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 30.0,
        max_tokens: int = 512,
        temperature: float = 0.1,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._timeout = httpx.Timeout(timeout_seconds)
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._external_client = client

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def _endpoint(self) -> str:
        return f"{self._base_url}/chat/completions"

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _payload(self, messages: list[dict[str, str]], *, stream: bool) -> dict[str, Any]:
        return {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "stream": stream,
        }

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        """Stream completion token deltas from an OpenAI-compatible SSE endpoint."""
        own_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout)
        try:
            async with client.stream(
                "POST",
                self._endpoint,
                headers=self._headers(),
                json=self._payload(messages, stream=True),
                timeout=self._timeout,
            ) as response:
                if response.status_code == 429:
                    raise LLMError(
                        "LLM rate limit or quota exceeded. Please try again later.",
                        code="llm_rate_limited",
                    )
                if response.status_code in {401, 403}:
                    logger.error("LLM authentication failed (HTTP %d).", response.status_code)
                    raise LLMError(
                        "LLM authentication failed. Check server LLM configuration.",
                        code="llm_auth_error",
                    )
                if response.status_code >= 400:
                    logger.error("LLM API error (HTTP %d).", response.status_code)
                    raise LLMError(
                        f"LLM service returned HTTP {response.status_code}.",
                        code="llm_api_error",
                    )

                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    try:
                        chunk = json.loads(raw)
                    except json.JSONDecodeError:
                        logger.warning("Skipping malformed SSE chunk from LLM provider.")
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        yield content
        except LLMError:
            raise
        except httpx.TimeoutException as exc:
            logger.warning("LLM request timed out.")
            raise LLMError("LLM request timed out.", code="llm_timeout") from exc
        except httpx.HTTPError as exc:
            logger.warning("LLM network error: %s", type(exc).__name__)
            raise LLMError("Unable to reach the LLM service.", code="llm_connection_error") from exc
        finally:
            if own_client:
                await client.aclose()

    async def generate(self, messages: list[dict[str, str]]) -> str:
        """Collect all streamed tokens into a single string."""
        parts: list[str] = []
        async for token in self.stream(messages):
            parts.append(token)
        return "".join(parts)


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Create the configured LLM provider, or UnconfiguredLLMProvider if unset."""
    if not settings.llm_configured:
        return UnconfiguredLLMProvider()
    assert settings.llm_base_url is not None
    assert settings.llm_api_key is not None
    assert settings.llm_model is not None
    return OpenAICompatibleLLMProvider(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key.get_secret_value(),
        model=settings.llm_model,
        timeout_seconds=settings.llm_timeout_seconds,
        max_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
    )
