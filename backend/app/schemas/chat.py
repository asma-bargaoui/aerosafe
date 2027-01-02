"""Chat API request and response schemas (aligned with Cahier des charges ch. 12)."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Filters(BaseModel):
    """Optional metadata filters applied during hybrid retrieval."""

    model_config = ConfigDict(extra="forbid")

    flight_phase: str | None = Field(default=None, max_length=120)
    aircraft: str | None = Field(default=None, max_length=120)
    year_min: int | None = Field(default=None, ge=1988, le=2100)
    year_max: int | None = Field(default=None, ge=1988, le=2100)

    @model_validator(mode="after")
    def _validate_year_range(self) -> Filters:
        if (
            self.year_min is not None
            and self.year_max is not None
            and self.year_min > self.year_max
        ):
            raise ValueError("year_min must be less than or equal to year_max.")
        return self


class QueryRequest(BaseModel):
    """Validated payload for POST /api/v1/chat/stream and /api/v1/chat/sync."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    prompt: str = Field(..., min_length=3, max_length=500)
    session_id: UUID | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    filters: Filters | None = None


class CitationResponse(BaseModel):
    """Evidence citation returned alongside answers."""

    model_config = ConfigDict(extra="ignore")

    index: int
    chunk_id: str
    acn: str | None = None
    text: str
    score: float
    rrf_score: float | None = None
    date: str | None = None
    aircraft: str | None = None
    flight_phase: str | list[str] | None = None
    anomaly: str | list[str] | None = None
    sha256: str | None = None
    ingested_at: str | None = None
    source_url: str | None = None


class ChatSyncResponse(BaseModel):
    """Non-streaming response for POST /api/v1/chat/sync."""

    model_config = ConfigDict(extra="ignore")

    session_id: str
    query_id: int | None = None
    answer: str
    citations: list[CitationResponse] = Field(default_factory=list)
    refused: bool = False
    confidence: float = 0.0
    best_score: float = 0.0
    missing_citations: bool = False
    invalid_citations: list[int] = Field(default_factory=list)
    ttft_ms: float | None = None
    total_latency_ms: float = 0.0
    latencies: dict[str, Any] = Field(default_factory=dict)
    degraded: bool = False
    warnings: list[str] = Field(default_factory=list)
