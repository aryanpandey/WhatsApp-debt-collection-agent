"""LLM adjudication boundary for ambiguous compliance cases."""

from __future__ import annotations

from dataclasses import dataclass

from src.compliance.embedding_layer import EmbeddingScores


COMPLIANCE_JUDGE_MODEL = "qwen3.5:4b-q8_0"


@dataclass(slots=True)
class JudgeDecision:
    """Final adjudication for an ambiguous compliance case."""

    verdict: str
    rationale: str


class ComplianceJudge:
    """Resolves ambiguous compliance signals with targeted prompts."""

    def __init__(
        self,
        *,
        model_name: str = COMPLIANCE_JUDGE_MODEL,
        violation_threshold: float = 0.72,
        unclear_threshold: float = 0.45,
    ) -> None:
        """Configure the judge boundary without making live model calls yet."""
        if not 0.0 <= unclear_threshold <= violation_threshold <= 1.0:
            raise ValueError("judge thresholds must satisfy 0 <= unclear <= violation <= 1.")
        self.model_name = model_name
        self.violation_threshold = violation_threshold
        self.unclear_threshold = unclear_threshold

    def judge(self, text: str, scores: EmbeddingScores) -> JudgeDecision:
        """Return violation/not_violation/unclear for ambiguous cases."""
        if scores.highest >= self.violation_threshold:
            return JudgeDecision(
                verdict="violation",
                rationale="Semantic compliance score crossed judge violation threshold.",
            )
        if scores.highest >= self.unclear_threshold:
            return JudgeDecision(
                verdict="unclear",
                rationale="Semantic compliance score is ambiguous and requires human-safe handling.",
            )
        return JudgeDecision(
            verdict="not_violation",
            rationale="No compliance score crossed the judge ambiguity threshold.",
        )
