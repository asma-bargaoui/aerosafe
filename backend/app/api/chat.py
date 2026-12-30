"""Chat API endpoints including Server-Sent Events streaming."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncGenerator
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, Request
from sse_starlette.sse import EventSourceResponse

from app.api.deps import get_db_manager, get_rag_service
from app.core.database import DatabaseManager, session_scope
from app.core.exceptions import AeroSafeError
from app.schemas.chat import ChatSyncResponse, CitationResponse, QueryRequest
from app.services.persistence import record_rag_exchange
from app.services.rag import RAGService

router = APIRouter(prefix="/api/v1/chat", tags=["Chat"])
logger = logging.getLogger(__name__)


def _encode_sse(payload: dict[str, Any]) -> dict[str, str]:
    """Encode an event dictionary as UTF-8 JSON for Contract C SSE streaming."""
    return {"data": json.dumps(payload, ensure_ascii=False)}


async def _persist_exchange_safely(
    db_manager: DatabaseManager | None,
    *,
    session_id: str,
    prompt: str,
    answer: str,
    citations: list[dict[str, Any]],
    done_event: dict[str, Any],
) -> int | None:
    """Persist a completed RAG turn to PostgreSQL without crashing the stream on DB errors."""
    if db_manager is None:
        return None
    try:
        async with session_scope(db_manager.session_factory) as session:
            row = await record_rag_exchange(
                session,
                session_id=session_id,
                prompt=prompt,
                answer=answer,
                citations=citations,
                total_latency_ms=done_event.get("total_latency_ms"),
                ttft_ms=done_event.get("ttft_ms"),
                confidence=done_event.get("confidence"),
                refused=bool(done_event.get("refused", False)),
                missing_citations=bool(done_event.get("missing_citations", False)),
                invalid_citations=list(done_event.get("invalid_citations", [])),
                model=done_event.get("model"),
            )
            return row.id
    except Exception:
        logger.exception("Failed to persist RAG exchange for session_id=%s", session_id)
    return None


async def event_stream(
    req: QueryRequest,
    *,
    rag_service: RAGService,
    db_manager: DatabaseManager | None,
    request: Request,
) -> AsyncGenerator[dict[str, str], None]:
    """Stream RAG pipeline events over SSE matching Contract C."""
    session_id = str(req.session_id or uuid4())
    filters = req.filters.model_dump(exclude_none=True) if req.filters else None

    citations: list[dict[str, Any]] = []
    answer_parts: list[str] = []

    try:
        async for event in rag_service.stream_answer(
            req.prompt,
            filters=filters,
            top_k=req.top_k,
        ):
            if await request.is_disconnected():
                logger.info("Client disconnected during SSE stream (session_id=%s).", session_id)
                break

            event_type = event.get("type")
            if event_type == "sources":
                citations = list(event.get("citations", []))
                yield _encode_sse(event)
            elif event_type == "token":
                answer_parts.append(str(event.get("content", "")))
                yield _encode_sse(event)
            elif event_type == "done":
                enriched = dict(event)
                enriched["session_id"] = session_id
                query_id = await _persist_exchange_safely(
                    db_manager,
                    session_id=session_id,
                    prompt=req.prompt,
                    answer="".join(answer_parts),
                    citations=citations,
                    done_event=enriched,
                )
                if query_id is not None:
                    enriched["query_id"] = query_id
                yield _encode_sse(enriched)
            else:
                yield _encode_sse(event)
    except asyncio.CancelledError:
        logger.info("SSE stream cancelled by client (session_id=%s).", session_id)
        raise
    except ValueError as exc:
        logger.warning("Invalid request during SSE stream (session_id=%s): %s", session_id, exc)
        yield _encode_sse(
            {
                "type": "error",
                "code": "validation_error",
                "status_code": 422,
                "message": str(exc),
            }
        )
    except AeroSafeError as exc:
        logger.warning("RAG error during SSE stream [%s]: %s", exc.code, exc.message)
        yield _encode_sse(
            {
                "type": "error",
                "code": exc.code,
                "status_code": exc.status_code,
                "message": exc.message,
            }
        )
    except Exception:
        logger.exception("Unexpected error during SSE stream (session_id=%s).", session_id)
        yield _encode_sse(
            {
                "type": "error",
                "code": "internal_error",
                "status_code": 500,
                "message": "Service temporarily unavailable.",
            }
        )


@router.post(
    "/stream",
    summary="Stream RAG response via Server-Sent Events",
    response_class=EventSourceResponse,
)
async def chat_stream(
    payload: QueryRequest,
    request: Request,
    rag_service: RAGService = Depends(get_rag_service),
) -> EventSourceResponse:
    """Validate user prompt and stream hybrid RAG events over SSE (UTF-8 JSON)."""
    db_manager: DatabaseManager | None = getattr(request.app.state, "db_manager", None)
    return EventSourceResponse(
        event_stream(
            payload,
            rag_service=rag_service,
            db_manager=db_manager,
            request=request,
        ),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post(
    "/sync",
    response_model=ChatSyncResponse,
    summary="Generate complete RAG response in a single JSON payload",
)
async def chat_sync(
    payload: QueryRequest,
    rag_service: RAGService = Depends(get_rag_service),
    db_manager: DatabaseManager = Depends(get_db_manager),
) -> ChatSyncResponse:
    """Execute the RAG pipeline and return the complete grounded answer with sources."""
    session_id = str(payload.session_id or uuid4())
    filters = payload.filters.model_dump(exclude_none=True) if payload.filters else None

    result = await rag_service.answer(
        payload.prompt,
        filters=filters,
        top_k=payload.top_k,
    )
    query_id = await _persist_exchange_safely(
        db_manager,
        session_id=session_id,
        prompt=payload.prompt,
        answer=result["answer"],
        citations=result["citations"],
        done_event=result,
    )

    return ChatSyncResponse(
        session_id=session_id,
        query_id=query_id,
        answer=result["answer"],
        citations=[CitationResponse.model_validate(c) for c in result["citations"]],
        refused=bool(result["refused"]),
        confidence=float(result["confidence"]),
        best_score=float(result["best_score"]),
        missing_citations=bool(result["missing_citations"]),
        invalid_citations=list(result["invalid_citations"]),
        ttft_ms=result["ttft_ms"],
        total_latency_ms=float(result["total_latency_ms"]),
        latencies=dict(result["latencies"]),
        degraded=bool(result["degraded"]),
        warnings=list(result["warnings"]),
    )
