"""LLM adjudication contracts for ambiguous compliance cases."""

from __future__ import annotations

from dataclasses import dataclass

from src.compliance.embedding_layer import EmbeddingScores


@dataclass(slots=True)
class JudgeDecision:
    """Final adjudication for an ambiguous compliance case."""

    verdict: str
    rationale: str


class ComplianceJudge:
    """Resolves ambiguous compliance signals with targeted prompts."""

    def judge(self, text: str, scores: EmbeddingScores) -> JudgeDecision:
        """Return violation/not_violation/unclear for ambiguous cases."""
        raise NotImplementedError

