"""Conversation management and paginated query history endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db_session
from app.schemas.history import (
    ConversationCreate,
    ConversationDetail,
    ConversationListResponse,
    ConversationRead,
    HistoryItem,
    HistoryResponse,
    MessageCreate,
    MessageRead,
)
from app.services.persistence import (
    add_message,
    create_conversation,
    delete_conversation,
    get_conversation_with_messages,
    list_conversations,
    list_history,
)

router = APIRouter(prefix="/api/v1", tags=["History"])


@router.get(
    "/history",
    response_model=HistoryResponse,
    summary="List paginated query/answer history",
)
async def get_history(
    limit: int = Query(default=10, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    session_id: UUID | None = Query(default=None),
    session: AsyncSession = Depends(get_db_session),
) -> HistoryResponse:
    """Return persisted RAG exchanges with cited chunks and feedback summaries."""
    rows, total = await list_history(
        session,
        limit=limit,
        offset=offset,
        session_id=str(session_id) if session_id else None,
    )
    return HistoryResponse(
        items=[HistoryItem.model_validate(row) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/conversations",
    response_model=ConversationRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new conversation",
)
async def create_conversation_endpoint(
    payload: ConversationCreate,
    session: AsyncSession = Depends(get_db_session),
) -> ConversationRead:
    """Create a conversation container to group messages and RAG queries."""
    conv = await create_conversation(session, title=payload.title)
    return ConversationRead.model_validate(conv)


@router.get(
    "/conversations",
    response_model=ConversationListResponse,
    summary="List conversations",
)
async def list_conversations_endpoint(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    session: AsyncSession = Depends(get_db_session),
) -> ConversationListResponse:
    """Return paginated conversations sorted by most recently updated."""
    rows, total = await list_conversations(session, limit=limit, offset=offset)
    return ConversationListResponse(
        items=[ConversationRead.model_validate(row) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationDetail,
    summary="Retrieve a conversation with its messages",
)
async def get_conversation_endpoint(
    conversation_id: UUID,
    session: AsyncSession = Depends(get_db_session),
) -> ConversationDetail:
    """Fetch a conversation and its ordered message history."""
    conv = await get_conversation_with_messages(session, str(conversation_id))
    return ConversationDetail.model_validate(conv)


@router.post(
    "/conversations/{conversation_id}/messages",
    response_model=MessageRead,
    status_code=status.HTTP_201_CREATED,
    summary="Add a message to a conversation",
)
async def add_message_endpoint(
    conversation_id: UUID,
    payload: MessageCreate,
    session: AsyncSession = Depends(get_db_session),
) -> MessageRead:
    """Append a user, assistant, or system message to an existing conversation."""
    msg = await add_message(
        session,
        str(conversation_id),
        role=payload.role,
        content=payload.content,
    )
    return MessageRead.model_validate(msg)


@router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a conversation",
)
async def delete_conversation_endpoint(
    conversation_id: UUID,
    session: AsyncSession = Depends(get_db_session),
) -> Response:
    """Delete a conversation and cascade all associated messages, queries, and feedback."""
    await delete_conversation(session, str(conversation_id))
    return Response(status_code=status.HTTP_204_NO_CONTENT)
