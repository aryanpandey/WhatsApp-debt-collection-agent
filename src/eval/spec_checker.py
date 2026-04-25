"""Spec conformance checker contracts."""

from __future__ import annotations

from src.domain.models import ConversationTurn
from src.eval.report_models import Violation


class SpecChecker:
    """Detects transition/action/timing/amount violations against spec."""

    def check_transitions(self, turns: list[ConversationTurn]) -> list[Violation]:
        """Return violations for invalid or illegal state transitions."""
        raise NotImplementedError

    def check_actions(self, turns: list[ConversationTurn]) -> list[Violation]:
        """Return violations for action-state mismatch issues."""
        raise NotImplementedError

    def check_timing(self, turns: list[ConversationTurn]) -> list[Violation]:
        """Return violations for quiet-hours and follow-up spacing rules."""
        raise NotImplementedError

    def check_amounts(self, turns: list[ConversationTurn]) -> list[Violation]:
        """Return violations for POS/TOS/floor and quoting guardrails."""
        raise NotImplementedError

