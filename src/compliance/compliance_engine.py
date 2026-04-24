"""Unified compliance decision contracts."""

from __future__ import annotations

from src.compliance.embedding_layer import EmbeddingComplianceLayer
from src.compliance.llm_judge import ComplianceJudge
from src.compliance.rule_layer import RuleLayer
from src.domain.models import ComplianceDecision, ConversationContext


class ComplianceEngine:
    """Runs layered compliance checks and returns escalation requirements."""

    def __init__(
        self,
        rule_layer: RuleLayer,
        embedding_layer: EmbeddingComplianceLayer,
        judge: ComplianceJudge,
    ) -> None:
        """Bind rule, embedding, and judge layers for unified compliance checks."""
        self.rule_layer = rule_layer
        self.embedding_layer = embedding_layer
        self.judge = judge

    def evaluate(self, text: str, context: ConversationContext) -> ComplianceDecision:
        """Return final compliance decision used by policy override logic."""
        raise NotImplementedError

