"""Prompt construction for LLM-assisted components."""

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
        *,
        compliance_mismatch_type: str | None = None,
        previous_response: str | None = None,
        correction_guidance: str | None = None,
    ) -> str:
        """Construct response-generation prompt with strategy and guardrails."""
        lines = [
            "You are a compliant debt-resolution assistant.",
            f"Conversation id: {context.conversation_id}",
            f"Spec state: {spec_state.value}",
            f"Strategy: {strategy}",
            f"Preferred language: {context.metadata.get('preferred_language', 'english')}",
            "Hard constraints:",
            "- Do not disclose sensitive account details unless verification is complete.",
            "- If DNC, legal threat, abuse, or severe hardship is present, hand off safely.",
            "- Match the borrower's preferred language when known.",
            "- Keep the response concise, respectful, and non-coercive.",
        ]
        if classification is not None:
            lines.append(f"Borrower classification: {classification.value}")
        if micro_state is not None:
            lines.append(f"Negotiation belief state: {micro_state.as_probability_dict()}")
        if compliance_mismatch_type:
            lines.extend(
                [
                    "Compliance correction required.",
                    f"Mismatch type: {compliance_mismatch_type}",
                    f"Previous non-compliant response: {previous_response or ''}",
                    f"Correction guidance: {correction_guidance or 'Regenerate safely and fix the mismatch.'}",
                ]
            )
        return "\n".join(lines)
