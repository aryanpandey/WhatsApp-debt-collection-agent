"""Transport-level DTOs for webhook handlers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class BorrowerMessageRequest:
    """Inbound request payload for borrower message webhooks."""

    conversation_id: str
    borrower_id: str
    text: str
    timestamp_iso: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SystemEventRequest:
    """Inbound request payload for system event webhooks."""

    conversation_id: str
    event_type: str
    timestamp_iso: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class WebhookResponse:
    """Standardized webhook response envelope."""

    accepted: bool
    message: str
    conversation_id: str
    queued: bool = False

