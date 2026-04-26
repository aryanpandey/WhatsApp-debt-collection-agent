"""Pydantic models for localhost runtime APIs."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.local_runtime.demo_profiles import DEFAULT_DEMO_CONVERSATION_ID


class ChatRequest(BaseModel):
    """Inbound chat payload for local simulation."""

    message: str = Field(min_length=1, max_length=2000)
    conversation_id: str = Field(default=DEFAULT_DEMO_CONVERSATION_ID)


class ChatResponse(BaseModel):
    """Outbound chat payload containing generated response and snapshot."""

    conversation_id: str
    reply: str
    snapshot: dict


class ResetRequest(BaseModel):
    """Request payload to reset a conversation."""

    conversation_id: str = Field(default=DEFAULT_DEMO_CONVERSATION_ID)


class ResetResponse(BaseModel):
    """Response payload for reset operation."""

    conversation_id: str
    reset: bool
    snapshot: dict


class ConfirmPaymentRequest(BaseModel):
    """Request payload for operator payment confirmation."""

    conversation_id: str = Field(default=DEFAULT_DEMO_CONVERSATION_ID)


class ConfirmPaymentResponse(BaseModel):
    """Response payload after confirming payment."""

    conversation_id: str
    confirmed: bool
    snapshot: dict
