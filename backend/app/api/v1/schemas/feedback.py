"""Wire shape for thumbs-up/down feedback on an answer."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class FeedbackCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversation_id: int = Field(ge=1)
    score: Literal[0, 1]  # 1 = thumbs up, 0 = thumbs down
