"""Prompt construction for LLM-assisted components."""

from __future__ import annotations

from src.domain.models import ConversationContext
from src.integrations.ollama_client import AGENT_SYSTEM_PROMPT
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

    def build_response_messages(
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
    ) -> list[dict[str, str]]:
        """Build chat messages matching the SFT training format for response generation."""
        language = context.metadata.get("preferred_language", context.metadata.get("language", "english"))
        dpd = context.metadata.get("dpd", "unknown")
        pos = context.pos if context.pos is not None else context.metadata.get("pos", "unknown")
        tos = context.tos if context.tos is not None else context.metadata.get("tos", "unknown")

        lines = [
            "Task: generate_safe_response",
            f"Language: {language}",
            f"DPD: {dpd}",
            f"POS: {pos}",
            f"TOS: {tos}",
        ]
        recent_conversation = context.metadata.get("recent_conversation")
        if recent_conversation:
            lines.append("Recent conversation:")
            lines.append(recent_conversation)
        if compliance_mismatch_type:
            lines.extend(
                [
                    "Compliance correction required.",
                    f"Mismatch type: {compliance_mismatch_type}",
                    f"Previous non-compliant response: {previous_response or ''}",
                    f"Correction guidance: {correction_guidance or 'Regenerate safely and fix the mismatch.'}",
                ]
            )
        lines.append("Generate the next compliant borrower-facing response only.")
        return [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(lines)},
        ]
