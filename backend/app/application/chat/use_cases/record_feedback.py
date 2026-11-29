"""Record a thumbs-up/down on an answer, against the account that clicked it."""

from app.application.chat.ports import FeedbackTracker
from app.application.common.uow import UnitOfWorkFactory
from app.domain.chat.errors import ConversationNotFound


class RecordFeedback:
    """Record a thumbs-up/down against the account that clicked it."""

    def __init__(self, uow_factory: UnitOfWorkFactory, tracker: FeedbackTracker) -> None:
        self._uow_factory = uow_factory
        self._tracker = tracker

    async def __call__(self, conversation_id: int, owner_id: int, score: int) -> None:
        # Ownership check first, with the same shape GetConversation uses:
        # someone else's thread id is reported as missing, not forbidden.
        async with self._uow_factory() as uow:
            if await uow.conversations.get(conversation_id, owner_id) is None:
                raise ConversationNotFound(conversation_id)
        # Outside the unit of work: nothing is written, and a slow event
        # send must not hold a database session.
        self._tracker.track_feedback(str(owner_id), score)
