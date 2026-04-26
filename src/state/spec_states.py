"""Spec state machine contracts and enums (hard constraints)."""

from __future__ import annotations

from enum import Enum
from typing import Final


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
    CLEAR_RESPONSE = "clear_response"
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

    _PROGRESSION_STATES: Final[set[SpecState]] = {
        SpecState.NEW,
        SpecState.MESSAGE_RECEIVED,
        SpecState.VERIFICATION,
        SpecState.INTENT_ASKED,
        SpecState.SETTLEMENT_EXPLAINED,
        SpecState.AMOUNT_PENDING,
        SpecState.AMOUNT_SENT,
        SpecState.DATE_AMOUNT_ASKED,
        SpecState.PAYMENT_CONFIRMED,
    }
    _TERMINAL_STATES: Final[set[SpecState]] = {
        SpecState.ESCALATED,
        SpecState.DORMANT,
    }
    _TRANSITIONS: Final[dict[SpecState, set[SpecState]]] = {
        SpecState.NEW: {SpecState.MESSAGE_RECEIVED, SpecState.ESCALATED, SpecState.DORMANT},
        SpecState.MESSAGE_RECEIVED: {SpecState.VERIFICATION, SpecState.INTENT_ASKED, SpecState.ESCALATED, SpecState.DORMANT},
        SpecState.VERIFICATION: {SpecState.INTENT_ASKED, SpecState.ESCALATED, SpecState.DORMANT},
        SpecState.INTENT_ASKED: {SpecState.SETTLEMENT_EXPLAINED, SpecState.ESCALATED, SpecState.DORMANT},
        SpecState.SETTLEMENT_EXPLAINED: {
            SpecState.AMOUNT_PENDING,
            SpecState.INTENT_ASKED,
            SpecState.ESCALATED,
            SpecState.DORMANT,
        },
        SpecState.AMOUNT_PENDING: {
            SpecState.AMOUNT_SENT,
            SpecState.INTENT_ASKED,
            SpecState.ESCALATED,
            SpecState.DORMANT,
        },
        SpecState.AMOUNT_SENT: {SpecState.DATE_AMOUNT_ASKED, SpecState.ESCALATED, SpecState.DORMANT},
        SpecState.DATE_AMOUNT_ASKED: {
            SpecState.PAYMENT_CONFIRMED,
            SpecState.ESCALATED,
            SpecState.DORMANT,
        },
        SpecState.PAYMENT_CONFIRMED: {SpecState.ESCALATED, SpecState.DORMANT},
        SpecState.ESCALATED: set(),
        SpecState.DORMANT: set(),
    }

    def get_initial_state(self) -> SpecState:
        """Return the initial spec state for a new conversation."""
        return SpecState.NEW

    def is_terminal_state(self, state: SpecState) -> bool:
        """Check whether a state is terminal and conversation-ending."""
        return state in self._TERMINAL_STATES

    def allowed_next_states(self, state: SpecState) -> set[SpecState]:
        """Return legal next states from the current state."""
        return set(self._TRANSITIONS[state])

    def can_transition(self, from_state: SpecState, to_state: SpecState) -> bool:
        """Return whether the proposed transition is spec-legal."""
        if self.is_terminal_state(from_state):
            return False

        # Self-transition is valid for progression states.
        if from_state == to_state:
            return from_state in self._PROGRESSION_STATES

        # payment_received event can move any progression state to payment_confirmed.
        if from_state in self._PROGRESSION_STATES and to_state == SpecState.PAYMENT_CONFIRMED:
            return True

        if to_state in self._TRANSITIONS[from_state]:
            # Backward transitions require explicit exception checks.
            if to_state == SpecState.INTENT_ASKED and from_state in {
                SpecState.SETTLEMENT_EXPLAINED,
                SpecState.AMOUNT_PENDING,
            }:
                return False
            return True

        return False

    def validate_backward_exception(
        self,
        from_state: SpecState,
        to_state: SpecState,
        classification: BorrowerClassification | None,
        confidence: ConfidenceLevel | None,
    ) -> bool:
        """Validate the one allowed backward transition exception."""
        return (
            from_state in {SpecState.SETTLEMENT_EXPLAINED, SpecState.AMOUNT_PENDING}
            and to_state == SpecState.INTENT_ASKED
            and classification == BorrowerClassification.UNCLEAR
            and confidence == ConfidenceLevel.LOW
        )

    def validate_transition(
        self,
        from_state: SpecState,
        to_state: SpecState,
        classification: BorrowerClassification | None = None,
        confidence: ConfidenceLevel | None = None,
    ) -> bool:
        """Validate transition, including backward exception semantics."""
        if self.validate_backward_exception(from_state, to_state, classification, confidence):
            return True
        return self.can_transition(from_state, to_state)
