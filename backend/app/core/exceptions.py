"""Custom exceptions and centralized FastAPI exception handlers."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)


class AeroSafeError(Exception):
    """Base application error carrying a safe HTTP status and error code."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        details: Any | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        self.details = details


class NotFoundError(AeroSafeError):
    """Requested resource does not exist."""

    status_code = status.HTTP_404_NOT_FOUND
    code = "not_found"


class BadRequestError(AeroSafeError):
    """Invalid request input."""

    status_code = status.HTTP_400_BAD_REQUEST
    code = "bad_request"


class DatabaseError(AeroSafeError):
    """Database connectivity or persistence failure."""

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    code = "database_unavailable"


class VectorStoreError(AeroSafeError):
    """Qdrant vector store connectivity or collection failure."""

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    code = "vector_store_unavailable"


class LLMError(AeroSafeError):
    """LLM provider error (unconfigured, timeout, quota, or API error)."""

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    code = "llm_unavailable"


class LLMNotConfiguredError(LLMError):
    """Raised when no LLM provider credentials are configured."""

    code = "llm_not_configured"


def build_error_payload(
    *,
    code: str,
    message: str,
    status_code: int,
    details: Any | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Build a consistent JSON error envelope without stack traces."""
    payload: dict[str, Any] = {
        "error": {
            "code": code,
            "message": message,
            "status_code": status_code,
            "timestamp": datetime.now(UTC).isoformat(),
        }
    }
    if details is not None:
        payload["error"]["details"] = details
    if request_id is not None:
        payload["error"]["request_id"] = request_id
    return payload


def _get_request_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


def register_exception_handlers(app: FastAPI) -> None:
    """Attach centralized exception handlers to the FastAPI application."""

    @app.exception_handler(AeroSafeError)
    async def aerosafe_error_handler(request: Request, exc: AeroSafeError) -> JSONResponse:
        if exc.status_code >= 500:
            logger.error("AeroSafeError [%s] on %s: %s", exc.code, request.url.path, exc.message)
        else:
            logger.warning("AeroSafeError [%s] on %s: %s", exc.code, request.url.path, exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_payload(
                code=exc.code,
                message=exc.message,
                status_code=exc.status_code,
                details=exc.details,
                request_id=_get_request_id(request),
            ),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        clean_errors = [
            {
                "field": ".".join(str(part) for part in err.get("loc", ())),
                "message": err.get("msg", "Invalid value"),
                "type": err.get("type", "value_error"),
            }
            for err in exc.errors()
        ]
        logger.warning("Validation error on %s: %d issue(s)", request.url.path, len(clean_errors))
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=build_error_payload(
                code="validation_error",
                message="Invalid request payload or parameters.",
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                details=clean_errors,
                request_id=_get_request_id(request),
            ),
        )

    @app.exception_handler(SQLAlchemyError)
    async def sqlalchemy_error_handler(request: Request, exc: SQLAlchemyError) -> JSONResponse:
        logger.exception("Database error on %s", request.url.path)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=build_error_payload(
                code="database_error",
                message="A database error occurred. Please try again later.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                request_id=_get_request_id(request),
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_payload(
                code=f"http_{exc.status_code}",
                message=str(exc.detail),
                status_code=exc.status_code,
                request_id=_get_request_id(request),
            ),
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception on %s", request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=build_error_payload(
                code="internal_error",
                message="An unexpected server error occurred.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                request_id=_get_request_id(request),
            ),
        )
