"""Prompt construction contracts for LLM-assisted components."""

from __future__ import annotations

from src.domain.models import ConversationContext
from src.state.micro_states import ProbabilisticMicroState
from src.state.spec_states import BorrowerClassification, SpecState


class PromptBuilder:
    """Builds structured prompts for classification, micro-state, and response tasks."""

    def build_classification_prompt(self, context: ConversationContext, user_text: str) -> str:
        """Construct prompt template for intent classification."""
        raise NotImplementedError

    def build_micro_state_prompt(self, context: ConversationContext, user_text: str) -> str:
        """Construct prompt template for micro-state inference."""
        raise NotImplementedError

    def build_response_prompt(
        self,
        context: ConversationContext,
        spec_state: SpecState,
        classification: BorrowerClassification | None,
        micro_state: ProbabilisticMicroState | None,
        strategy: str,
    ) -> str:
        """Construct response-generation prompt with strategy and guardrails."""
        raise NotImplementedError
