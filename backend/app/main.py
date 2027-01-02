"""AeroSafe AI FastAPI application entrypoint (M4 Backend)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from qdrant_client import QdrantClient

from app.api.chat import router as chat_router
from app.api.feedback import router as feedback_router
from app.api.history import router as history_router
from app.core.config import Settings, get_settings
from app.core.database import DatabaseManager, build_database_manager
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.schemas.common import HealthResponse
from app.services.dense import DenseSearch, build_fastembed_embedder, check_qdrant_health
from app.services.llm import build_llm_provider
from app.services.rag import RAGService
from app.services.rag_service import RagEngineService, build_rag_service
from app.services.retrieval import HybridRetriever

logger = logging.getLogger(__name__)


def _build_qdrant_client(settings: Settings) -> QdrantClient:
    api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    return QdrantClient(
        url=settings.effective_qdrant_url,
        api_key=api_key,
        timeout=max(1, int(settings.qdrant_timeout_seconds)),
    )


def _init_retrieval(settings: Settings, qdrant_client: QdrantClient | None) -> HybridRetriever:
    dense_search: DenseSearch | None = None
    if settings.preload_retrieval and qdrant_client is not None:
        try:
            embedder = build_fastembed_embedder(model_name=settings.embedding_model)
            dense_search = DenseSearch(
                client=qdrant_client,
                embed=embedder,
                collection=settings.qdrant_collection,
            )
            logger.info(
                "DenseSearch initialized (model=%s, collection=%s).",
                settings.embedding_model,
                settings.qdrant_collection,
            )
        except Exception as exc:
            logger.warning(
                "Embedding model unavailable at startup (%s); running without dense search.",
                type(exc).__name__,
            )
    return HybridRetriever.from_jsonl(
        settings.chunks_path,
        dense_search=dense_search,
        rrf_k=settings.rrf_k,
        per_method_top_k=settings.retrieval_top_k_per_method,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the AeroSafe AI FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.settings = cfg
        logger.info(
            "Starting %s v%s (env=%s, db=%s, qdrant=%s, llm_configured=%s)",
            cfg.app_name,
            cfg.app_version,
            cfg.app_env,
            cfg.safe_database_target,
            cfg.effective_qdrant_url,
            cfg.llm_configured,
        )

        # 1. PostgreSQL / SQLAlchemy
        db_manager: DatabaseManager = build_database_manager(cfg)
        application.state.db_manager = db_manager
        if cfg.db_auto_init:
            try:
                await db_manager.init_models()
            except Exception as exc:
                logger.warning(
                    "Database initialization deferred at startup (%s).",
                    type(exc).__name__,
                )

        # 2. Qdrant client
        qdrant_client: QdrantClient | None = None
        try:
            qdrant_client = _build_qdrant_client(cfg)
        except Exception as exc:
            logger.warning("Qdrant client initialization failed (%s).", type(exc).__name__)
        application.state.qdrant_client = qdrant_client

        # 3. Hybrid Retriever (loaded off the event loop to avoid blocking startup)
        retriever = await asyncio.to_thread(_init_retrieval, cfg, qdrant_client)
        application.state.retriever = retriever

        # 4. LLM provider & RAG Service
        llm_provider = build_llm_provider(cfg)
        application.state.llm_provider = llm_provider
        rag_service: RAGService | RagEngineService = RAGService(
            retriever=retriever,
            llm_provider=llm_provider,
            refusal_threshold=cfg.refusal_threshold,
        )
        if cfg.preload_retrieval and cfg.llm_configured and qdrant_client is not None:
            try:
                rag_service = await build_rag_service(cfg, qdrant_client)
            except Exception:
                logger.exception("M2 RAG engine unavailable; using the basic RAGService.")
        application.state.rag_service = rag_service

        try:
            yield
        finally:
            logger.info("Shutting down %s...", cfg.app_name)
            if qdrant_client is not None:
                try:
                    qdrant_client.close()
                except Exception:
                    logger.warning("Error closing Qdrant client.")
            await db_manager.close()

    application = FastAPI(
        title=cfg.app_name,
        description=(
            "AeroSafe AI Backend API (M4): hybrid retrieval over NASA ASRS incident reports, "
            "grounded RAG streaming via SSE, conversation history, and user feedback."
        ),
        version=cfg.app_version,
        lifespan=lifespan,
    )

    # CORS configured strictly from environment variables
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
    )

    # Request correlation ID middleware
    @application.middleware("http")
    async def attach_request_id(request: Request, call_next: Any) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid4())
        request.state.request_id = request_id
        response: Response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    register_exception_handlers(application)

    @application.get("/health", response_model=HealthResponse, tags=["Health"])
    async def health(request: Request) -> HealthResponse:
        """Check API, PostgreSQL, Qdrant, retrieval corpus, and LLM readiness."""
        current_cfg: Settings = getattr(request.app.state, "settings", cfg)
        db_manager: DatabaseManager | None = getattr(request.app.state, "db_manager", None)
        qdrant_client: QdrantClient | None = getattr(request.app.state, "qdrant_client", None)
        retriever: HybridRetriever | None = getattr(request.app.state, "retriever", None)

        db_health: dict[str, Any]
        if db_manager is not None:
            db_health = await db_manager.check_health()
        else:
            db_health = {"status": "error", "error": "Database manager not initialized"}

        qdrant_health: dict[str, Any]
        if qdrant_client is not None:
            qdrant_health = await asyncio.to_thread(
                check_qdrant_health, qdrant_client, current_cfg.qdrant_collection
            )
        else:
            qdrant_health = {"status": "error", "error": "Qdrant client not initialized"}

        retrieval_health: dict[str, Any] = {
            "status": "ok" if (retriever and retriever.corpus_size > 0) else "degraded",
            "bm25_chunks": retriever.corpus_size if retriever else 0,
            "dense_enabled": bool(retriever and retriever.dense_search is not None),
            "engine": type(getattr(request.app.state, "rag_service", None)).__name__,
        }

        llm_health: dict[str, Any] = {
            "status": "ok" if current_cfg.llm_configured else "unconfigured",
            "configured": current_cfg.llm_configured,
            "model": current_cfg.llm_model if current_cfg.llm_configured else None,
        }

        overall_ok = db_health.get("status") == "ok" and qdrant_health.get("status") == "ok"
        overall_status = "ok" if overall_ok else "degraded"

        return HealthResponse(
            status=overall_status,
            service=current_cfg.app_name,
            version=current_cfg.app_version,
            environment=current_cfg.app_env,
            components={
                "database": db_health,
                "qdrant": qdrant_health,
                "retrieval": retrieval_health,
                "llm": llm_health,
            },
        )

    application.include_router(chat_router)
    application.include_router(history_router)
    application.include_router(feedback_router)

    return application


app = create_app()
