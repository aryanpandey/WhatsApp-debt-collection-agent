"""Transition policy contracts linking inputs to candidate spec transitions."""

from __future__ import annotations

from src.state.spec_states import (
    BorrowerClassification,
    ConfidenceLevel,
    SpecState,
    SpecStateMachine,
    SystemEventType,
)


class TransitionResolver:
    """Resolves candidate next spec state before policy/compliance overrides."""

    def __init__(self, state_machine: SpecStateMachine | None = None) -> None:
        """Initialize resolver with optional state machine override."""
        self._state_machine = state_machine or SpecStateMachine()

    def from_borrower_signal(
        self,
        current_state: SpecState,
        classification: BorrowerClassification,
        confidence: ConfidenceLevel,
        *,
        verified_identity: bool = False,
        borrower_positive_response: bool = False,
        borrower_provided_date: bool = False,
    ) -> SpecState:
        """Map classification signal to candidate next spec state."""
        if current_state in {SpecState.ESCALATED, SpecState.DORMANT}:
            return current_state

        # Immediate escalation triggers (hardship is handled with empathy,
        # not escalation, so it is excluded here).
        if classification in {
            BorrowerClassification.REFUSES,
            BorrowerClassification.DISPUTES,
        }:
            return SpecState.ESCALATED

        if current_state == SpecState.NEW:
            return SpecState.MESSAGE_RECEIVED
        if current_state == SpecState.MESSAGE_RECEIVED:
            return SpecState.INTENT_ASKED if verified_identity else SpecState.VERIFICATION
        if current_state == SpecState.VERIFICATION:
            return SpecState.INTENT_ASKED if verified_identity else SpecState.VERIFICATION

        if current_state == SpecState.INTENT_ASKED:
            if classification in {
                BorrowerClassification.WANTS_SETTLEMENT,
                BorrowerClassification.WANTS_CLOSURE,
            }:
                return SpecState.SETTLEMENT_EXPLAINED
            return SpecState.INTENT_ASKED

        if current_state == SpecState.SETTLEMENT_EXPLAINED:
            if self._state_machine.validate_backward_exception(
                current_state,
                SpecState.INTENT_ASKED,
                classification,
                confidence,
            ):
                return SpecState.INTENT_ASKED
            return SpecState.AMOUNT_PENDING if borrower_positive_response else SpecState.SETTLEMENT_EXPLAINED

        if current_state == SpecState.AMOUNT_PENDING:
            if self._state_machine.validate_backward_exception(
                current_state,
                SpecState.INTENT_ASKED,
                classification,
                confidence,
            ):
                return SpecState.INTENT_ASKED
            return SpecState.AMOUNT_PENDING

        if current_state == SpecState.AMOUNT_SENT:
            return SpecState.DATE_AMOUNT_ASKED if borrower_positive_response else SpecState.AMOUNT_SENT

        if current_state == SpecState.DATE_AMOUNT_ASKED:
            return SpecState.PAYMENT_CONFIRMED if borrower_provided_date else SpecState.DATE_AMOUNT_ASKED

        return current_state

    def from_system_event(
        self,
        current_state: SpecState,
        event_type: SystemEventType,
    ) -> SpecState:
        """Map system event to candidate next spec state."""
        if current_state in {SpecState.ESCALATED, SpecState.DORMANT}:
            return current_state

        if event_type == SystemEventType.PAYMENT_RECEIVED:
            return SpecState.PAYMENT_CONFIRMED
        if event_type == SystemEventType.TIMEOUT:
            return SpecState.DORMANT
        if event_type == SystemEventType.ZCM_RESPONSE and current_state == SpecState.AMOUNT_PENDING:
            return SpecState.AMOUNT_SENT
        if event_type == SystemEventType.ZCM_TIMEOUT and current_state == SpecState.AMOUNT_PENDING:
            return SpecState.ESCALATED
        return current_state
