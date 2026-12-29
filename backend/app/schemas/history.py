"""Conversation and query history Pydantic v2 schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class MessageCreate(BaseModel):
    """Payload to append a message to an existing conversation."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    role: Literal["user", "assistant", "system"]
    content: str = Field(..., min_length=1, max_length=10000)


class MessageRead(BaseModel):
    """Serialized conversation message."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    conversation_id: str
    role: str
    content: str
    created_at: datetime


class ConversationCreate(BaseModel):
    """Payload to explicitly create a conversation."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str | None = Field(default=None, max_length=255)


class ConversationRead(BaseModel):
    """Summary representation of a conversation."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str | None = None
    created_at: datetime
    updated_at: datetime


class ConversationDetail(ConversationRead):
    """Conversation with its ordered messages."""

    messages: list[MessageRead] = Field(default_factory=list)


class ConversationListResponse(BaseModel):
    """Paginated list of conversations."""

    items: list[ConversationRead]
    total: int
    limit: int
    offset: int


class CitedChunkRead(BaseModel):
    """Serialized cited evidence chunk stored for a historical query."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    citation_index: int | None = None
    chunk_id: str
    acn: str | None = None
    text: str
    score: float | None = None
    source: str | None = None


class HistoryFeedbackSummary(BaseModel):
    """Lightweight feedback summary attached to a history entry."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    useful: bool
    comment: str | None = None
    created_at: datetime


class HistoryItem(BaseModel):
    """Single RAG query/answer entry returned by GET /api/v1/history."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: str
    created_at: datetime
    prompt: str
    answer: str
    total_latency_ms: float | None = None
    ttft_ms: float | None = None
    confidence: float | None = None
    refused: bool
    missing_citations: bool
    invalid_citations: list[int] = Field(default_factory=list)
    cited_chunks: list[CitedChunkRead] = Field(default_factory=list)
    feedbacks: list[HistoryFeedbackSummary] = Field(default_factory=list)


class HistoryResponse(BaseModel):
    """Paginated response for GET /api/v1/history."""

    items: list[HistoryItem]
    total: int
    limit: int
    offset: int
