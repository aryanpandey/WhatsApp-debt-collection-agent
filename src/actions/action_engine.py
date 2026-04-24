"""Action mapping contracts from transitions to action intents."""

from __future__ import annotations

from src.actions.action_models import ActionRequest
from src.state.spec_states import SpecState


class ActionEngine:
    """Maps valid transitions to valid action requests."""

    def decide_action(
        self,
        conversation_id: str,
        from_state: SpecState,
        to_state: SpecState,
    ) -> ActionRequest | None:
        """Return action request for transition, or None for no action."""
        raise NotImplementedError

    def validate_amount_guardrails(
        self,
        pos: float | None,
        tos: float | None,
        settlement_floor: float | None,
        quoted_amount: float | None,
    ) -> None:
        """Validate POS/TOS/floor constraints before sending amount."""
        raise NotImplementedError

