from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field

class Role(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"

class Message(BaseModel):
    role: Role
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class ContextMetadata(BaseModel):
    configured_input_budget: int
    configured_max_output_tokens: int
    last_successful_prompt_tokens: int
    retained_complete_turns: int
    pairs_pruned_on_request: int
    finish_reason: Optional[str] = None
    model_used: Optional[str] = None

class CreateSessionResponse(BaseModel):
    session_id: str
    created_at: datetime
    storage_backend: Optional[str] = None
    session_idle_minutes: Optional[int] = None

class SessionSnapshotResponse(BaseModel):
    session_id: str
    messages: list[Message]
    context: ContextMetadata
    storage_backend: Optional[str] = None
    session_idle_minutes: Optional[int] = None

class SendMessageRequest(BaseModel):
    request_id: str = Field(..., description="Unique client request ID for idempotency")
    content: str = Field(..., description="User message content")

class SendMessageResponse(BaseModel):
    user_message: Message
    model_message: Message
    context: ContextMetadata

class ErrorDetail(BaseModel):
    code: str
    message: str
    details: Optional[dict[str, Any]] = None

class ErrorEnvelope(BaseModel):
    error: ErrorDetail
