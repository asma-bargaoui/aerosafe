"""Tests for SQLAlchemy models, relationships, CRUD operations, and transactions."""

from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import select

from app.core.database import DatabaseManager, session_scope
from app.core.exceptions import NotFoundError
from app.models.tables import CitedChunk, Conversation, Feedback, Incident, Message, SessionQuery
from app.services.persistence import (
    add_message,
    create_conversation,
    create_feedback,
    delete_conversation,
    get_conversation_with_messages,
    list_conversations,
    list_feedback_for_query,
    list_history,
    record_rag_exchange,
)


@pytest.fixture
async def db_manager():
    manager = DatabaseManager("sqlite+aiosqlite:///:memory:")
    await manager.init_models()
    health = await manager.check_health()
    assert health["status"] == "ok"
    yield manager
    await manager.close()


async def test_incident_model_crud(db_manager):
    async with session_scope(db_manager.session_factory) as session:
        incident = Incident(
            acn="1780062",
            date="2021-01",
            aircraft="B737-800",
            flight_phase="Cruise",
            anomaly=["Conflict NMAC"],
            factors=["Human Factors"],
            detector=["Automation Aircraft RA"],
            conditions=["VMC"],
            synopsis="Sample synopsis",
            narrative="Sample narrative text.",
        )
        session.add(incident)
        await session.commit()

        fetched = await session.get(Incident, "1780062")
        assert fetched is not None
        assert fetched.flight_phase == "Cruise"
        assert fetched.detector == ["Automation Aircraft RA"]


async def test_conversation_message_crud_and_cascade_delete(db_manager):
    async with session_scope(db_manager.session_factory) as session:
        conv = await create_conversation(session, title="Approach review")
        msg1 = await add_message(session, conv.id, role="user", content="What happened?")
        msg2 = await add_message(session, conv.id, role="assistant", content="TCAS RA [1].")

        loaded = await get_conversation_with_messages(session, conv.id)
        assert [m.id for m in loaded.messages] == [msg1.id, msg2.id]

        items, total = await list_conversations(session)
        assert total == 1
        assert items[0].id == conv.id

        await delete_conversation(session, conv.id)
        with pytest.raises(NotFoundError):
            await get_conversation_with_messages(session, conv.id)

        remaining_msgs = (await session.execute(select(Message))).scalars().all()
        assert remaining_msgs == []


async def test_record_rag_exchange_and_feedback_relationships(db_manager):
    session_id = str(uuid4())
    async with session_scope(db_manager.session_factory) as session:
        query_row = await record_rag_exchange(
            session,
            session_id=session_id,
            prompt="TCAS RA during approach?",
            answer="Reported factors include traffic conflict [1].",
            citations=[
                {
                    "index": 1,
                    "chunk_id": "asrs-123-0",
                    "acn": "123",
                    "text": "TCAS RA occurred during final approach.",
                    "score": 0.91,
                    "source_url": "https://asrs.arc.nasa.gov/search/database.html",
                }
            ],
            total_latency_ms=120.5,
            ttft_ms=45.2,
            confidence=0.91,
            refused=False,
            model="test-model",
        )

        rows, total = await list_history(session, limit=10, offset=0, session_id=session_id)
        assert total == 1
        assert rows[0].id == query_row.id
        assert len(rows[0].cited_chunks) == 1
        assert rows[0].cited_chunks[0].chunk_id == "asrs-123-0"

        fb = await create_feedback(
            session,
            query_id=query_row.id,
            useful=True,
            comment="Helpful citations.",
        )
        assert fb.useful is True

        entries = await list_feedback_for_query(session, query_row.id)
        assert len(entries) == 1
        assert entries[0].comment == "Helpful citations."

        # Verify cascade deletes chunks, queries, feedbacks
        await delete_conversation(session, session_id)
        assert (await session.execute(select(SessionQuery))).scalars().all() == []
        assert (await session.execute(select(CitedChunk))).scalars().all() == []
        assert (await session.execute(select(Feedback))).scalars().all() == []


async def test_session_scope_rolls_back_on_error(db_manager):
    conv_id = str(uuid4())
    rolled_back = False

    with pytest.raises(RuntimeError, match="forced failure"):
        async with session_scope(db_manager.session_factory) as session:
            original_rollback = session.rollback

            async def _spy_rollback() -> None:
                nonlocal rolled_back
                rolled_back = True
                await original_rollback()

            session.rollback = _spy_rollback  # type: ignore[method-assign]
            session.add(Conversation(id=conv_id, title="Should rollback"))
            await session.flush()
            assert await session.get(Conversation, conv_id) is not None
            raise RuntimeError("forced failure")

    assert rolled_back is True

    async with session_scope(db_manager.session_factory) as verification_session:
        assert await verification_session.get(Conversation, conv_id) is None
