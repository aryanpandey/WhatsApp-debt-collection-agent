"""Micro-state quality checker contracts."""

from __future__ import annotations

from src.domain.models import ConversationTurn
from src.eval.report_models import Violation


class MicroStateChecker:
    """Evaluates micro-state inference consistency and strategy alignment."""

    def check_consistency(self, turns: list[ConversationTurn]) -> list[Violation]:
        """Return violations for unstable or contradictory micro-state inference."""
        raise NotImplementedError

    def check_strategy_fit(self, turns: list[ConversationTurn]) -> list[Violation]:
        """Return violations where strategy mismatched inferred micro-state."""
        raise NotImplementedError

