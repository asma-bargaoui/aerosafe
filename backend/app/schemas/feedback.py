"""Feedback API request and response schemas."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator


class FeedbackCreate(BaseModel):
    """Payload for POST /api/v1/feedback.

    Follows Cahier des charges ch. 7.5 (`useful: bool`, `comment: str | None`),
    linked to a `query_id` (session_queries) and/or `message_id` (messages).
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query_id: int | None = Field(default=None, ge=1)
    message_id: int | None = Field(default=None, ge=1)
    useful: bool
    comment: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def _validate_target(self) -> FeedbackCreate:
        if self.query_id is None and self.message_id is None:
            raise ValueError("Either 'query_id' or 'message_id' must be provided.")
        return self


class FeedbackRead(BaseModel):
    """Serialized feedback record."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    query_id: int | None = None
    message_id: int | None = None
    useful: bool
    comment: str | None = None
    created_at: datetime
