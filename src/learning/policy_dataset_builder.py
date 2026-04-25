"""Policy dataset construction contracts."""

from __future__ import annotations

from dataclasses import dataclass

from src.domain.models import ConversationTurn


@dataclass(slots=True)
class PolicySample:
    """Single training sample for policy optimization."""

    state_features: dict[str, str]
    action: str
    reward: float


class PolicyDatasetBuilder:
    """Builds training datasets from conversation logs and reports."""

    def build(self, turns: list[ConversationTurn]) -> list[PolicySample]:
        """Create policy samples from turn traces and stored outcomes."""
        raise NotImplementedError

