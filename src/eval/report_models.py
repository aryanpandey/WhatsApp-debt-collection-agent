"""Evaluation report model contracts."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class Violation:
    """Represents a single evaluator finding."""

    category: str
    severity: str
    message: str
    turn_index: int | None = None
    code: str | None = None


@dataclass(slots=True)
class EvaluationReport:
    """Aggregated evaluation output for one conversation."""

    conversation_id: str
    violations: list[Violation] = field(default_factory=list)
    quality_score: float = 0.0
    risk_score: float = 0.0
    summary: str = ""

