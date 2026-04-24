"""Amount invariants and validation guardrails."""

from __future__ import annotations


DEFAULT_ACCOUNT_DATA_ISSUE_MESSAGE = (
    "There seems to be an issue with your account details. "
    "We will validate this and get back to you shortly."
)


class AmountValidationError(ValueError):
    """
    Amount validation failure that preserves user-safe fallback messaging.

    This remains a ValueError subtype so deterministic guards can fail fast while
    caller layers (orchestrator/response engine) can recover gracefully by
    sending `user_safe_message` to the borrower.
    """

    def __init__(
        self,
        technical_message: str,
        *,
        user_safe_message: str = DEFAULT_ACCOUNT_DATA_ISSUE_MESSAGE,
    ) -> None:
        super().__init__(technical_message)
        self.user_safe_message = user_safe_message


class AmountValidator:
    """Validates POS/TOS/floor consistency and settlement amount bounds."""

    def validate_account_invariants(
        self,
        *,
        pos: float,
        tos: float,
        settlement_floor: float,
    ) -> None:
        """Validate static account invariants required by the spec."""
        if pos > tos:
            raise AmountValidationError("Invalid account data: POS cannot be greater than TOS.")
        if settlement_floor > pos:
            raise AmountValidationError(
                "Invalid account data: settlement floor cannot be greater than POS."
            )

    def validate_settlement_amount(
        self,
        *,
        settlement_amount: float,
        settlement_floor: float,
        tos: float,
    ) -> None:
        """Validate quoted settlement amount is within [settlement_floor, TOS]."""
        if settlement_amount < settlement_floor or settlement_amount > tos:
            raise AmountValidationError(
                "Invalid settlement amount: must be between floor and TOS (inclusive)."
            )

    def can_accept_borrower_offer(self, *, offered_amount: float, settlement_floor: float) -> bool:
        """
        Check if borrower offer can be accepted directly.

        Offers below floor must not be accepted directly; they require counter/escalation.
        """
        return offered_amount >= settlement_floor
