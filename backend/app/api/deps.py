"""FastAPI dependency providers pulling initialized services from app.state."""

from __future__ import annotations

from collections.abc import AsyncGenerator

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.database import DatabaseManager, session_scope
from app.core.exceptions import AeroSafeError, DatabaseError
from app.services.rag import RAGService


def get_app_settings(request: Request) -> Settings:
    """Return Settings stored on app.state (or cached fallback)."""
    settings = getattr(request.app.state, "settings", None)
    if settings is None:
        return get_settings()
    return settings


def get_db_manager(request: Request) -> DatabaseManager:
    """Return the DatabaseManager attached to app.state."""
    manager: DatabaseManager | None = getattr(request.app.state, "db_manager", None)
    if manager is None:
        raise DatabaseError("Database manager is not initialized.")
    return manager


async def get_db_session(
    manager: DatabaseManager = Depends(get_db_manager),
) -> AsyncGenerator[AsyncSession, None]:
    """Yield an async SQLAlchemy session with automatic rollback on failure."""
    async with session_scope(manager.session_factory) as session:
        yield session


def get_rag_service(request: Request) -> RAGService:
    """Return the initialized RAGService from app.state."""
    service: RAGService | None = getattr(request.app.state, "rag_service", None)
    if service is None:
        raise AeroSafeError(
            "RAG service is not initialized.",
            code="rag_unavailable",
            status_code=503,
        )
    return service
