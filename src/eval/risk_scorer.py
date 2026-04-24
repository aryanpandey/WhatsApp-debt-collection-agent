"""Conversation risk scoring contracts."""

from __future__ import annotations

from src.eval.report_models import Violation


class RiskScorer:
    """Computes risk score from violations and compliance exposure."""

    def score(self, violations: list[Violation]) -> float:
        """Return normalized risk score for downstream monitoring."""
        raise NotImplementedError

