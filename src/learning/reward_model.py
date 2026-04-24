"""Reward model contracts for policy optimization."""

from __future__ import annotations

from src.eval.report_models import EvaluationReport


class RewardModel:
    """Maps evaluation outcomes to scalar rewards for RL training."""

    def compute_reward(self, report: EvaluationReport) -> float:
        """Return scalar reward balancing payment success and safety."""
        raise NotImplementedError

