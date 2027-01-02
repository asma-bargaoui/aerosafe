"""Async database persistence helpers with proper transaction handling."""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.exceptions import NotFoundError
from app.models.tables import (
    AuditLog,
    CitedChunk,
    Conversation,
    Feedback,
    Message,
    SessionQuery,
    utc_now,
)

logger = logging.getLogger(__name__)


async def get_or_create_conversation(
    session: AsyncSession,
    conversation_id: str,
    *,
    title: str | None = None,
) -> Conversation:
    """Return existing conversation or create a new one with the provided ID."""
    conv = await session.get(Conversation, conversation_id)
    if conv is None:
        conv = Conversation(id=conversation_id, title=title[:255] if title else None)
        session.add(conv)
        await session.flush()
    return conv


async def create_conversation(
    session: AsyncSession,
    *,
    conversation_id: str | None = None,
    title: str | None = None,
) -> Conversation:
    """Create and persist a new conversation record."""
    kwargs: dict[str, Any] = {"title": title[:255] if title else None}
    if conversation_id:
        kwargs["id"] = conversation_id
    conv = Conversation(**kwargs)
    session.add(conv)
    await session.commit()
    await session.refresh(conv)
    return conv


async def get_conversation_with_messages(
    session: AsyncSession,
    conversation_id: str,
) -> Conversation:
    """Fetch a conversation along with its messages, raising NotFoundError if absent."""
    stmt = (
        select(Conversation)
        .options(selectinload(Conversation.messages))
        .where(Conversation.id == conversation_id)
    )
    result = await session.execute(stmt)
    conv = result.scalar_one_or_none()
    if conv is None:
        raise NotFoundError(f"Conversation '{conversation_id}' not found.")
    return conv


async def list_conversations(
    session: AsyncSession,
    *,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[Conversation], int]:
    """List conversations ordered by most recently updated with pagination."""
    total_stmt = select(func.count()).select_from(Conversation)
    total = int((await session.execute(total_stmt)).scalar_one())

    stmt = (
        select(Conversation)
        .order_by(Conversation.updated_at.desc(), Conversation.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    rows = list((await session.execute(stmt)).scalars().all())
    return rows, total


async def delete_conversation(session: AsyncSession, conversation_id: str) -> None:
    """Delete a conversation and cascade its messages, queries, and feedback."""
    conv = await session.get(Conversation, conversation_id)
    if conv is None:
        raise NotFoundError(f"Conversation '{conversation_id}' not found.")
    await session.delete(conv)
    await session.commit()


async def add_message(
    session: AsyncSession,
    conversation_id: str,
    *,
    role: str,
    content: str,
) -> Message:
    """Append a message to an existing conversation."""
    conv = await session.get(Conversation, conversation_id)
    if conv is None:
        raise NotFoundError(f"Conversation '{conversation_id}' not found.")
    msg = Message(conversation_id=conversation_id, role=role, content=content)
    conv.updated_at = utc_now()
    session.add(msg)
    await session.commit()
    await session.refresh(msg)
    return msg


async def record_rag_exchange(
    session: AsyncSession,
    *,
    session_id: str,
    prompt: str,
    answer: str,
    citations: list[dict[str, Any]],
    total_latency_ms: float | None = None,
    ttft_ms: float | None = None,
    confidence: float | None = None,
    refused: bool = False,
    missing_citations: bool = False,
    invalid_citations: list[int] | None = None,
    model: str | None = None,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
    cost_usd: float | None = None,
) -> SessionQuery:
    """Atomically persist a RAG chat turn (conversation, messages, query, citations, audit)."""
    try:
        conv = await get_or_create_conversation(
            session,
            session_id,
            title=prompt[:80],
        )
        conv.updated_at = utc_now()

        session.add(Message(conversation_id=session_id, role="user", content=prompt))
        session.add(Message(conversation_id=session_id, role="assistant", content=answer))

        query_row = SessionQuery(
            session_id=session_id,
            prompt=prompt,
            answer=answer,
            total_latency_ms=total_latency_ms,
            ttft_ms=ttft_ms,
            confidence=confidence,
            refused=refused,
            missing_citations=missing_citations,
            invalid_citations=list(invalid_citations or []),
        )
        session.add(query_row)
        await session.flush()

        for cite in citations:
            session.add(
                CitedChunk(
                    query_id=query_row.id,
                    citation_index=cite.get("index"),
                    chunk_id=str(cite.get("chunk_id", "")),
                    acn=cite.get("acn"),
                    text=str(cite.get("text", "")),
                    score=cite.get("score"),
                    source=cite.get("source_url"),
                )
            )

        if model or tokens_in is not None or tokens_out is not None or cost_usd is not None:
            session.add(
                AuditLog(
                    query_id=query_row.id,
                    model=model,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    cost_usd=cost_usd,
                )
            )

        await session.commit()
        await session.refresh(query_row)
        return query_row
    except Exception:
        await session.rollback()
        raise


async def list_history(
    session: AsyncSession,
    *,
    limit: int = 10,
    offset: int = 0,
    session_id: str | None = None,
) -> tuple[list[SessionQuery], int]:
    """Return paginated SessionQuery records with their cited chunks."""
    count_stmt = select(func.count()).select_from(SessionQuery)
    query_stmt = (
        select(SessionQuery)
        .options(selectinload(SessionQuery.cited_chunks), selectinload(SessionQuery.feedbacks))
        .order_by(SessionQuery.created_at.desc(), SessionQuery.id.desc())
    )
    if session_id:
        count_stmt = count_stmt.where(SessionQuery.session_id == session_id)
        query_stmt = query_stmt.where(SessionQuery.session_id == session_id)

    total = int((await session.execute(count_stmt)).scalar_one())
    rows = list((await session.execute(query_stmt.limit(limit).offset(offset))).scalars().all())
    return rows, total


async def create_feedback(
    session: AsyncSession,
    *,
    useful: bool,
    comment: str | None = None,
    query_id: int | None = None,
    message_id: int | None = None,
) -> Feedback:
    """Persist feedback associated with an existing SessionQuery and/or Message."""
    if query_id is not None:
        target_query = await session.get(SessionQuery, query_id)
        if target_query is None:
            raise NotFoundError(f"Query '{query_id}' not found.")
    if message_id is not None:
        target_message = await session.get(Message, message_id)
        if target_message is None:
            raise NotFoundError(f"Message '{message_id}' not found.")

    feedback = Feedback(
        query_id=query_id,
        message_id=message_id,
        useful=useful,
        comment=comment,
    )
    session.add(feedback)
    await session.commit()
    await session.refresh(feedback)
    return feedback


async def list_feedback_for_query(
    session: AsyncSession,
    query_id: int,
) -> list[Feedback]:
    """Return all feedback entries recorded for a given SessionQuery ID."""
    target_query = await session.get(SessionQuery, query_id)
    if target_query is None:
        raise NotFoundError(f"Query '{query_id}' not found.")
    stmt = (
        select(Feedback)
        .where(Feedback.query_id == query_id)
        .order_by(Feedback.created_at.desc(), Feedback.id.desc())
    )
    return list((await session.execute(stmt)).scalars().all())
