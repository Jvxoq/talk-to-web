"""Feedback routes. Each body is parse -> call use case -> serialize."""

from fastapi import APIRouter, Response, status

from app.api.dependencies import CurrentUserDep, RecordFeedbackDep
from app.api.v1.schemas.feedback import FeedbackCreate

router = APIRouter(tags=["feedback"])


@router.post("/feedback/", status_code=status.HTTP_204_NO_CONTENT)
async def create_feedback(
    body: FeedbackCreate,
    use_case: RecordFeedbackDep,
    user: CurrentUserDep,
) -> Response:
    await use_case(body.conversation_id, user.user_id, body.score)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
