"""Dashboard export contracts."""

from __future__ import annotations

from src.eval.report_models import EvaluationReport


class DashboardExporter:
    """Exports evaluator/metrics output for BI and monitoring dashboards."""

    def export_daily_summary(self, reports: list[EvaluationReport]) -> str:
        """Create a daily summary artifact and return its reference id."""
        raise NotImplementedError

    def export_conversation_trace(self, conversation_id: str) -> str:
        """Create trace artifact for a single conversation and return reference."""
        raise NotImplementedError

