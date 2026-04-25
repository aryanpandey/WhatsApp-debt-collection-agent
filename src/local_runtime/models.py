"""Pydantic models for localhost runtime APIs."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Inbound chat payload for local simulation."""

    message: str = Field(min_length=1, max_length=2000)
    conversation_id: str = Field(default="local-demo")


class ChatResponse(BaseModel):
    """Outbound chat payload containing generated response and snapshot."""

    conversation_id: str
    reply: str
    snapshot: dict


class ResetRequest(BaseModel):
    """Request payload to reset a conversation."""

    conversation_id: str = Field(default="local-demo")


class ResetResponse(BaseModel):
    """Response payload for reset operation."""

    conversation_id: str
    reset: bool
    snapshot: dict

