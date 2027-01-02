"""Feedback API endpoints for rating assistant answers."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Path, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db_session
from app.schemas.feedback import FeedbackCreate, FeedbackRead
from app.services.persistence import create_feedback, list_feedback_for_query

router = APIRouter(prefix="/api/v1/feedback", tags=["Feedback"])


@router.post(
    "",
    response_model=FeedbackRead,
    status_code=status.HTTP_201_CREATED,
    summary="Submit user feedback for a query or message",
)
async def submit_feedback(
    payload: FeedbackCreate,
    session: AsyncSession = Depends(get_db_session),
) -> FeedbackRead:
    """Store a useful/not-useful rating associated with an existing query or message."""
    feedback = await create_feedback(
        session,
        useful=payload.useful,
        comment=payload.comment,
        query_id=payload.query_id,
        message_id=payload.message_id,
    )
    return FeedbackRead.model_validate(feedback)


@router.get(
    "/{query_id}",
    response_model=list[FeedbackRead],
    summary="Retrieve feedback recorded for a query",
)
async def get_query_feedback(
    query_id: int = Path(..., ge=1),
    session: AsyncSession = Depends(get_db_session),
) -> list[FeedbackRead]:
    """Return all feedback entries attached to the specified query ID."""
    entries = await list_feedback_for_query(session, query_id)
    return [FeedbackRead.model_validate(entry) for entry in entries]
