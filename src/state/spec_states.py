"""Spec state machine contracts and enums (hard constraints)."""

from __future__ import annotations

from enum import Enum


class SpecState(str, Enum):
    """Spec-defined progression and terminal states."""

    NEW = "new"
    MESSAGE_RECEIVED = "message_received"
    VERIFICATION = "verification"
    INTENT_ASKED = "intent_asked"
    SETTLEMENT_EXPLAINED = "settlement_explained"
    AMOUNT_PENDING = "amount_pending"
    AMOUNT_SENT = "amount_sent"
    DATE_AMOUNT_ASKED = "date_amount_asked"
    PAYMENT_CONFIRMED = "payment_confirmed"
    ESCALATED = "escalated"
    DORMANT = "dormant"


class BorrowerClassification(str, Enum):
    """Allowed borrower message classifications from the spec."""

    UNCLEAR = "unclear"
    WANTS_SETTLEMENT = "wants_settlement"
    WANTS_CLOSURE = "wants_closure"
    REFUSES = "refuses"
    DISPUTES = "disputes"
    HARDSHIP = "hardship"
    ASKS_TIME = "asks_time"


class ConfidenceLevel(str, Enum):
    """Classifier confidence labels."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class SystemEventType(str, Enum):
    """Supported system event triggers."""

    TIMEOUT = "timeout"
    PAYMENT_RECEIVED = "payment_received"
    ZCM_RESPONSE = "zcm_response"
    ZCM_TIMEOUT = "zcm_timeout"


class SpecStateMachine:
    """Determines legal transitions and enforces spec invariants."""

    def get_initial_state(self) -> SpecState:
        """Return the initial spec state for a new conversation."""
        raise NotImplementedError

    def is_terminal_state(self, state: SpecState) -> bool:
        """Check whether a state is terminal and conversation-ending."""
        raise NotImplementedError

    def allowed_next_states(self, state: SpecState) -> set[SpecState]:
        """Return legal next states from the current state."""
        raise NotImplementedError

    def can_transition(self, from_state: SpecState, to_state: SpecState) -> bool:
        """Return whether the proposed transition is spec-legal."""
        raise NotImplementedError

    def validate_backward_exception(
        self,
        from_state: SpecState,
        to_state: SpecState,
        classification: BorrowerClassification | None,
        confidence: ConfidenceLevel | None,
    ) -> bool:
        """Validate the one allowed backward transition exception."""
        raise NotImplementedError

