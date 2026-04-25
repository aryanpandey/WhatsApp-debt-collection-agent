"""Compliance-specific evaluator contracts."""

from __future__ import annotations

from src.domain.models import ConversationTurn
from src.eval.report_models import Violation


class ComplianceChecker:
    """Detects DNC, hardship, language, and threat-related compliance failures."""

    def check(self, turns: list[ConversationTurn]) -> list[Violation]:
        """Return compliance violations found in the conversation."""
        raise NotImplementedError

