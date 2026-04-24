"""Unified compliance decision engine."""

from __future__ import annotations

from dataclasses import dataclass

from src.compliance.embedding_layer import EmbeddingComplianceLayer, EmbeddingScores
from src.compliance.llm_judge import ComplianceJudge
from src.compliance.rule_layer import RuleLayer
from src.domain.models import ComplianceDecision, ConversationContext


@dataclass(frozen=True, slots=True)
class ComplianceThresholds:
    """Thresholds for semantic compliance routing."""

    immediate_flag: float = 0.82
    judge_min: float = 0.45
    ignore_min: float = 0.25

    def __post_init__(self) -> None:
        """Validate monotonic threshold ordering."""
        if not 0.0 <= self.ignore_min <= self.judge_min <= self.immediate_flag <= 1.0:
            raise ValueError("thresholds must satisfy 0 <= ignore <= judge <= immediate <= 1.")


class ComplianceEngine:
    """Runs layered compliance checks and returns escalation requirements."""

    def __init__(
        self,
        rule_layer: RuleLayer,
        embedding_layer: EmbeddingComplianceLayer,
        judge: ComplianceJudge,
        *,
        thresholds: ComplianceThresholds | None = None,
    ) -> None:
        """Bind rule, embedding, and judge layers for unified compliance checks."""
        self.rule_layer = rule_layer
        self.embedding_layer = embedding_layer
        self.judge = judge
        self.thresholds = thresholds or ComplianceThresholds()

    def evaluate(self, text: str, context: ConversationContext) -> ComplianceDecision:
        """Return final compliance decision used by policy override logic."""
        rule_flags = self.rule_layer.detect(text)
        language_mismatch = _language_mismatch(context)
        if rule_flags.critical:
            reasons = list(rule_flags.matched_rules)
            if language_mismatch:
                reasons.append("language_mismatch")
            return ComplianceDecision(
                requires_escalation=True,
                reasons=_dedupe(reasons),
                dnc_detected=rule_flags.dnc,
                legal_threat_detected=rule_flags.legal_threat,
                abuse_detected=rule_flags.abuse,
                severe_hardship_detected=rule_flags.severe_hardship,
                language_mismatch_risk=language_mismatch,
            )

        scores = self.embedding_layer.score(text)
        dominant_category, dominant_score = _dominant_category(scores)

        reasons: list[str] = []
        semantic_violation = False
        if dominant_score >= self.thresholds.immediate_flag:
            semantic_violation = True
            reasons.append(f"semantic_{dominant_category}")
        elif dominant_score >= self.thresholds.judge_min:
            judge_decision = self.judge.judge(text, scores)
            if judge_decision.verdict in {"violation", "unclear"}:
                semantic_violation = True
                reasons.append(f"judge_{judge_decision.verdict}_{dominant_category}")
        elif dominant_score >= self.thresholds.ignore_min:
            reasons.append(f"semantic_low_signal_{dominant_category}")

        if language_mismatch:
            reasons.append("language_mismatch")

        requires_escalation = rule_flags.critical or semantic_violation
        return ComplianceDecision(
            requires_escalation=requires_escalation,
            reasons=_dedupe(reasons),
            dnc_detected=rule_flags.dnc or _semantic_category_hit("dnc", dominant_category, semantic_violation),
            legal_threat_detected=rule_flags.legal_threat
            or _semantic_category_hit("legal_threat", dominant_category, semantic_violation),
            abuse_detected=rule_flags.abuse or _semantic_category_hit("abuse", dominant_category, semantic_violation),
            severe_hardship_detected=rule_flags.severe_hardship
            or _semantic_category_hit("severe_hardship", dominant_category, semantic_violation),
            language_mismatch_risk=language_mismatch,
        )


def _dominant_category(scores: EmbeddingScores) -> tuple[str, float]:
    """Return highest-scoring semantic compliance category."""
    category_scores = {
        "dnc": scores.dnc,
        "legal_threat": scores.legal_threat,
        "abuse": scores.abuse,
        "severe_hardship": scores.severe_hardship,
    }
    return max(category_scores.items(), key=lambda item: item[1])


def _semantic_category_hit(category: str, dominant_category: str, semantic_violation: bool) -> bool:
    """Return whether semantic scoring escalated a specific category."""
    return semantic_violation and dominant_category == category


def _language_mismatch(context: ConversationContext) -> bool:
    """Detect language mismatch from context metadata when available."""
    expected = context.metadata.get("expected_language")
    detected = context.metadata.get("detected_language")
    return bool(expected and detected and expected != detected)


def _dedupe(items: list[str]) -> list[str]:
    """Deduplicate reasons while preserving order."""
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            output.append(item)
    return output
