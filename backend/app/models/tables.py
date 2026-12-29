"""SQLAlchemy 2.0 table definitions aligned with Cahier des charges ch. 7.5."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Incident(Base):
    """Structured ASRS incident record (populated by M1, read by M1/M3)."""

    __tablename__ = "incidents"

    acn: Mapped[str] = mapped_column(String(32), primary_key=True)
    date: Mapped[str | None] = mapped_column(String(16), nullable=True, index=True)
    aircraft: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    flight_phase: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    anomaly: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    factors: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    detector: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    conditions: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    synopsis: Mapped[str | None] = mapped_column(Text, nullable=True)
    narrative: Mapped[str | None] = mapped_column(Text, nullable=True)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class Conversation(Base):
    """Logical chat conversation / session container."""

    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False, index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )

    messages: Mapped[list[Message]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.created_at, Message.id",
    )
    queries: Mapped[list[SessionQuery]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="SessionQuery.created_at, SessionQuery.id",
    )


class Message(Base):
    """Individual user/assistant/system message inside a conversation."""

    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint("role IN ('user', 'assistant', 'system')", name="ck_messages_role"),
        Index("ix_messages_conversation_created", "conversation_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False, index=True
    )

    conversation: Mapped[Conversation] = relationship(back_populates="messages")
    feedbacks: Mapped[list[Feedback]] = relationship(
        back_populates="message",
        cascade="all, delete-orphan",
    )


class SessionQuery(Base):
    """Persisted RAG query/answer pair with telemetry (table from Cahier ch. 7.5)."""

    __tablename__ = "session_queries"
    __table_args__ = (Index("ix_session_queries_session_created", "session_id", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False, index=True
    )
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    total_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    ttft_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    refused: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    missing_citations: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    invalid_citations: Mapped[list[Any]] = mapped_column(JSON, default=list, nullable=False)

    conversation: Mapped[Conversation] = relationship(back_populates="queries")
    cited_chunks: Mapped[list[CitedChunk]] = relationship(
        back_populates="query",
        cascade="all, delete-orphan",
        order_by="CitedChunk.citation_index, CitedChunk.id",
    )
    audit_logs: Mapped[list[AuditLog]] = relationship(
        back_populates="query",
        cascade="all, delete-orphan",
    )
    feedbacks: Mapped[list[Feedback]] = relationship(
        back_populates="query",
        cascade="all, delete-orphan",
    )


class CitedChunk(Base):
    """Evidence chunk cited in a SessionQuery answer."""

    __tablename__ = "cited_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    query_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("session_queries.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    citation_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    chunk_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    acn: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str | None] = mapped_column(String(512), nullable=True)

    query: Mapped[SessionQuery] = relationship(back_populates="cited_chunks")


class AuditLog(Base):
    """Token usage and cost tracking per RAG query."""

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    query_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("session_queries.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    tokens_in: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tokens_out: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    query: Mapped[SessionQuery] = relationship(back_populates="audit_logs")


class Feedback(Base):
    """User rating (useful / not useful) linked to a query and/or message."""

    __tablename__ = "feedbacks"
    __table_args__ = (
        CheckConstraint(
            "query_id IS NOT NULL OR message_id IS NOT NULL",
            name="ck_feedbacks_target_present",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    query_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("session_queries.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    message_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("messages.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    useful: Mapped[bool] = mapped_column(Boolean, nullable=False)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False, index=True
    )

    query: Mapped[SessionQuery | None] = relationship(back_populates="feedbacks")
    message: Mapped[Message | None] = relationship(back_populates="feedbacks")
