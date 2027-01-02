"""Relie le moteur RAG de M2 a l'API de M4 (meme interface que RAGService)."""

import asyncio
import logging
from collections.abc import AsyncGenerator
from pathlib import Path

import openai
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.core.config import Settings
from app.core.exceptions import LLMError, VectorStoreError

from .factory import build_engine
from .generation import create_llm
from .rag_engine import RagEngine

logger = logging.getLogger(__name__)


class RagEngineService:
    """Donne au moteur les deux methodes attendues par l'API."""

    def __init__(self, engine: RagEngine, model: str | None = None):
        self.engine = engine
        self.model = model

    async def stream_answer(
        self, query: str, *, filters: dict | None = None, top_k: int = 5
    ) -> AsyncGenerator[dict, None]:
        """Evenements du moteur, avec les erreurs traduites pour l'API."""
        try:
            async for event in self.engine.query_rag(query, filters, top_k):
                if event["type"] == "done":
                    event = {**event, "model": self.model, "degraded": False, "warnings": []}
                yield event
        except openai.RateLimitError as exc:
            raise LLMError("LLM quota exceeded. Try again later.", code="llm_rate_limited") from exc
        except openai.APITimeoutError as exc:
            raise LLMError("LLM request timed out.", code="llm_timeout") from exc
        except openai.OpenAIError as exc:
            logger.warning("LLM error: %s", type(exc).__name__)
            raise LLMError("LLM service unavailable.", code="llm_api_error") from exc
        except (UnexpectedResponse, ResponseHandlingException) as exc:
            logger.warning("Qdrant error: %s", type(exc).__name__)
            raise VectorStoreError("Vector database is currently unavailable.") from exc

    async def answer(self, query: str, *, filters: dict | None = None, top_k: int = 5) -> dict:
        """Reponse complete en une fois, pour /chat/sync."""
        citations: list[dict] = []
        pieces: list[str] = []
        done: dict = {}
        async for event in self.stream_answer(query, filters=filters, top_k=top_k):
            if event["type"] == "sources":
                citations = event["citations"]
            elif event["type"] == "token":
                pieces.append(event["content"])
            elif event["type"] == "done":
                done = {key: value for key, value in event.items() if key != "type"}
        return {"answer": "".join(pieces), "citations": citations, **done}


async def build_rag_service(settings: Settings, client: QdrantClient) -> RagEngineService:
    """Construit et chauffe le moteur avec la configuration de l'API."""
    llm = create_llm(
        base_url=settings.llm_base_url or "",
        model=settings.llm_model or "",
        api_key=settings.llm_api_key.get_secret_value() if settings.llm_api_key else "",
        timeout=settings.llm_timeout_seconds,
    )
    engine = await asyncio.to_thread(
        build_engine,
        client,
        Path(settings.chunks_path),
        llm,
        collection=settings.qdrant_collection,
        threshold=settings.refusal_threshold,
    )
    try:
        await engine.warm_up()
    except Exception as exc:  # Qdrant peut demarrer apres l'API
        logger.warning("RAG warm-up skipped (%s).", type(exc).__name__)
    return RagEngineService(engine, settings.llm_model)
