"""RecordFeedback against fakes — no database, no network.

Ownership first, then a fire-and-forget tracker call outside the unit of work.
"""

import pytest

from app.application.chat.use_cases.record_feedback import RecordFeedback
from app.domain.chat.entities import Conversation
from app.domain.chat.errors import ConversationNotFound
from tests.fakes import UnitOfWorkSpy

OWNER = 123
STRANGER = 456


class SpyTracker:
    """Records what it was asked to track."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def track_feedback(self, user_id: str, score: int) -> None:
        self.calls.append((user_id, score))


def factory_with(conversation: Conversation | None) -> UnitOfWorkSpy:
    factory = UnitOfWorkSpy()
    if conversation is not None:
        factory.repository.rows[conversation.id or 0] = conversation
    return factory


def conversation(owner_id: int = OWNER, conversation_id: int = 3) -> Conversation:
    return Conversation(title="T", model_type="m", owner_id=owner_id, id=conversation_id)


async def test_tracks_feedback_with_the_id_as_str() -> None:
    factory = factory_with(conversation())
    tracker = SpyTracker()

    await RecordFeedback(factory, tracker)(3, OWNER, 1)

    assert tracker.calls == [("123", 1)]


async def test_thumbs_down_is_tracked_with_score_zero() -> None:
    factory = factory_with(conversation())
    tracker = SpyTracker()

    await RecordFeedback(factory, tracker)(3, OWNER, 0)

    assert tracker.calls == [("123", 0)]


async def test_unknown_conversation_raises_and_tracks_nothing() -> None:
    factory = UnitOfWorkSpy()
    tracker = SpyTracker()

    with pytest.raises(ConversationNotFound):
        await RecordFeedback(factory, tracker)(404, OWNER, 1)

    assert tracker.calls == []


async def test_foreign_conversation_is_reported_as_missing() -> None:
    # Someone else's thread id is missing, not forbidden - a 403 would confirm
    # the id exists and belongs to somebody.
    factory = factory_with(conversation(owner_id=STRANGER))
    tracker = SpyTracker()

    with pytest.raises(ConversationNotFound):
        await RecordFeedback(factory, tracker)(3, OWNER, 1)

    assert tracker.calls == []
