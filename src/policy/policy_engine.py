"""Policy decision contracts conditioned on spec and micro-states."""

from __future__ import annotations

from src.domain.models import ClassificationResult, ConversationContext, PolicyDecision
from src.state.micro_states import ProbabilisticMicroState
from src.state.spec_states import SpecState


class PolicyEngine:
    """Selects strategy and candidate next state from spec+micro context."""

    def decide(
        self,
        context: ConversationContext,
        current_state: SpecState,
        classification: ClassificationResult | None,
        micro_state: ProbabilisticMicroState | None,
    ) -> PolicyDecision:
        """Return policy output using probability thresholds from micro-state beliefs."""
        raise NotImplementedError

    def apply_compliance_override(
        self,
        decision: PolicyDecision,
        requires_escalation: bool,
    ) -> PolicyDecision:
        """Override policy decision when compliance requires immediate escalation."""
        raise NotImplementedError
