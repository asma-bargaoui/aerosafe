"""Common API schemas (health checks, error envelopes)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class HealthResponse(BaseModel):
    """Health endpoint payload reporting API, DB, Qdrant, and retrieval status."""

    model_config = ConfigDict(extra="ignore")

    status: str
    service: str
    version: str
    environment: str
    components: dict[str, Any]
