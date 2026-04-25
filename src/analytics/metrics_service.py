"""Metrics computation contracts."""

from __future__ import annotations

from src.eval.report_models import EvaluationReport


class MetricsService:
    """Computes operational, compliance, and conversion metrics."""

    def compute_conversion_metrics(self, reports: list[EvaluationReport]) -> dict[str, float]:
        """Return payment conversion and commitment metrics."""
        raise NotImplementedError

    def compute_compliance_metrics(self, reports: list[EvaluationReport]) -> dict[str, float]:
        """Return compliance breach rates and escalation rates."""
        raise NotImplementedError

    def compute_quality_metrics(self, reports: list[EvaluationReport]) -> dict[str, float]:
        """Return quality and efficiency distributions."""
        raise NotImplementedError

