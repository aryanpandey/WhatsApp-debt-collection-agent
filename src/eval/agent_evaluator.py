"""Top-level evaluator contracts."""

from __future__ import annotations

from src.domain.models import ConversationTurn
from src.eval.report_models import EvaluationReport


class AgentEvaluator:
    """Runs full multi-axis evaluation for offline and online monitoring."""

    def evaluate(self, conversation_id: str, turns: list[ConversationTurn]) -> EvaluationReport:
        """Return complete evaluation report for a conversation trace."""
        raise NotImplementedError

    def evaluate_batch(self, conversations: dict[str, list[ConversationTurn]]) -> list[EvaluationReport]:
        """Evaluate multiple conversations and return aggregate reports."""
        raise NotImplementedError

