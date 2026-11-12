from datetime import datetime

from pydantic import BaseModel, Field


class ChatMessageRequest(BaseModel):
    sessionId: str | None = None
    message: str = Field(..., min_length=1, max_length=4000)


class ChatMessageResponse(BaseModel):
    sessionId: str
    reply: str
    processedAt: datetime
