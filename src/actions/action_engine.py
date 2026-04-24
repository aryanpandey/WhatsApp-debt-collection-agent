"""Action mapping contracts from transitions to action intents."""

from __future__ import annotations

from datetime import date

from src.actions.action_models import ActionRequest, ActionType
from src.state.amount_rules import AmountValidator
from src.state.spec_states import SpecState


class ActionEngine:
    """Maps valid transitions to valid action requests."""

    def __init__(self, amount_validator: AmountValidator | None = None) -> None:
        """Initialize action engine with amount validation dependency."""
        self._amount_validator = amount_validator or AmountValidator()

    def decide_action(
        self,
        conversation_id: str,
        from_state: SpecState,
        to_state: SpecState,
        *,
        reason: str | None = None,
    ) -> ActionRequest | None:
        """Return action request for transition, or None for no action."""
        if to_state == SpecState.ESCALATED:
            if from_state == SpecState.AMOUNT_PENDING and reason == "zcm_timeout":
                return ActionRequest(conversation_id=conversation_id, action_type=ActionType.ZCM_TIMEOUT)
            return ActionRequest(conversation_id=conversation_id, action_type=ActionType.ESCALATE)

        transition_map: dict[tuple[SpecState, SpecState], ActionType] = {
            (SpecState.SETTLEMENT_EXPLAINED, SpecState.AMOUNT_PENDING): ActionType.REQUEST_SETTLEMENT_AMOUNT,
            (SpecState.AMOUNT_PENDING, SpecState.AMOUNT_SENT): ActionType.SEND_SETTLEMENT_AMOUNT,
            (SpecState.DATE_AMOUNT_ASKED, SpecState.PAYMENT_CONFIRMED): ActionType.CONFIRM_PAYMENT,
        }
        action_type = transition_map.get((from_state, to_state))
        if action_type is None:
            return None
        return ActionRequest(conversation_id=conversation_id, action_type=action_type)

    def validate_amount_guardrails(
        self,
        pos: float | None,
        tos: float | None,
        settlement_floor: float | None,
        quoted_amount: float | None,
    ) -> None:
        """Validate POS/TOS/floor constraints before sending amount."""
        if pos is None or tos is None or settlement_floor is None:
            raise ValueError("POS, TOS, and settlement floor must all be present.")
        self._amount_validator.validate_account_invariants(
            pos=pos,
            tos=tos,
            settlement_floor=settlement_floor,
        )
        if quoted_amount is None:
            raise ValueError("Quoted amount must be provided.")
        self._amount_validator.validate_settlement_amount(
            settlement_amount=quoted_amount,
            settlement_floor=settlement_floor,
            tos=tos,
        )

    def validate_action_transition(
        self,
        *,
        action_type: ActionType,
        from_state: SpecState,
        to_state: SpecState,
        payment_date: date | None = None,
        today: date | None = None,
    ) -> None:
        """Validate that action type is legal for the given transition."""
        allowed: dict[ActionType, tuple[SpecState, SpecState]] = {
            ActionType.REQUEST_SETTLEMENT_AMOUNT: (SpecState.SETTLEMENT_EXPLAINED, SpecState.AMOUNT_PENDING),
            ActionType.SEND_SETTLEMENT_AMOUNT: (SpecState.AMOUNT_PENDING, SpecState.AMOUNT_SENT),
            ActionType.CONFIRM_PAYMENT: (SpecState.DATE_AMOUNT_ASKED, SpecState.PAYMENT_CONFIRMED),
            ActionType.ZCM_TIMEOUT: (SpecState.AMOUNT_PENDING, SpecState.ESCALATED),
        }

        if action_type == ActionType.ESCALATE:
            if to_state != SpecState.ESCALATED:
                raise ValueError("Escalate action must transition to escalated state.")
            return

        expected = allowed.get(action_type)
        if expected is None or expected != (from_state, to_state):
            raise ValueError(
                f"Invalid transition for action {action_type.value}: {from_state.value} -> {to_state.value}."
            )

        if action_type == ActionType.CONFIRM_PAYMENT:
            if payment_date is None:
                raise ValueError("Payment date is required for confirm_payment.")
            reference_date = today or date.today()
            if payment_date <= reference_date:
                raise ValueError("Payment date must be in the future for confirm_payment.")
