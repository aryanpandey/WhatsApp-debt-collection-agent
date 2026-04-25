"""RL trainer interface contracts."""

from __future__ import annotations

from src.learning.policy_dataset_builder import PolicySample


class RLTrainer:
    """Trains and evaluates policy models on micro-state-conditioned data."""

    def train(self, samples: list[PolicySample]) -> str:
        """Train policy and return model/version identifier."""
        raise NotImplementedError

    def evaluate_candidate(self, model_id: str, samples: list[PolicySample]) -> dict[str, float]:
        """Run offline validation for a candidate policy model."""
        raise NotImplementedError

    def publish_candidate(self, model_id: str) -> None:
        """Promote validated policy model to production usage."""
        raise NotImplementedError

