"""Async SQLAlchemy 2.0 engine, session management, and health checks."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.core.config import Settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """Declarative base class for all SQLAlchemy ORM models."""


class DatabaseManager:
    """Owns the async SQLAlchemy engine and session factory for app lifespan."""

    def __init__(self, database_url: str, *, echo: bool = False) -> None:
        self.database_url = database_url
        connect_args: dict[str, Any] = {}
        engine_kwargs: dict[str, Any] = {"echo": echo, "future": True}

        if database_url.startswith("sqlite"):
            connect_args["check_same_thread"] = False
            engine_kwargs["connect_args"] = connect_args
        else:
            engine_kwargs["pool_pre_ping"] = True
            engine_kwargs["pool_size"] = 5
            engine_kwargs["max_overflow"] = 10

        self.engine: AsyncEngine = create_async_engine(database_url, **engine_kwargs)
        if database_url.startswith("sqlite"):

            @event.listens_for(self.engine.sync_engine, "connect")
            def _enable_sqlite_foreign_keys(dbapi_connection: Any, _record: Any) -> None:
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()

        self.session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            bind=self.engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )

    async def init_models(self) -> None:
        """Create database tables if they do not exist yet (safe idempotent init)."""
        # Import models to guarantee metadata registration before create_all.
        from app.models import tables as _tables  # noqa: F401

        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("Database schema initialized successfully.")

    async def check_health(self) -> dict[str, Any]:
        """Verify database connectivity with a lightweight SELECT 1 probe."""
        try:
            async with self.engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            return {"status": "ok"}
        except Exception as exc:
            logger.warning("Database health check failed: %s", type(exc).__name__)
            return {"status": "error", "error": "Database is unreachable"}

    async def close(self) -> None:
        """Dispose of all pooled database connections."""
        await self.engine.dispose()
        logger.info("Database connection pool closed.")


def build_database_manager(settings: Settings) -> DatabaseManager:
    """Create a DatabaseManager using resolved application settings."""
    return DatabaseManager(
        database_url=settings.effective_database_url,
        echo=(settings.log_level == "DEBUG" and settings.app_env == "development"),
    )


@asynccontextmanager
async def session_scope(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    """Yield an async session, rolling back on error and always closing it."""
    async with session_factory() as session:
        try:
            yield session
        except BaseException:
            if session.in_transaction():
                await session.rollback()
            raise
        finally:
            await session.close()
