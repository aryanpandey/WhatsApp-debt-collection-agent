"""Action model contracts mapped to state transitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ActionType(str, Enum):
    """Spec-aligned action types."""

    REQUEST_SETTLEMENT_AMOUNT = "request_settlement_amount"
    SEND_SETTLEMENT_AMOUNT = "send_settlement_amount"
    CONFIRM_PAYMENT = "confirm_payment"
    ESCALATE = "escalate"
    ZCM_TIMEOUT = "zcm_timeout"


@dataclass(slots=True)
class ActionRequest:
    """Request to execute a side-effecting action."""

    conversation_id: str
    action_type: ActionType
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ActionResult:
    """Outcome of an action execution."""

    success: bool
    action_type: ActionType
    details: dict[str, Any] = field(default_factory=dict)
    error_message: str | None = None

