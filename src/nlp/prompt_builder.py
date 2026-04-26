"""Prompt construction for LLM-assisted components."""

from __future__ import annotations

from src.domain.models import ConversationContext
from src.integrations.ollama_client import AGENT_SYSTEM_PROMPT
from src.state.micro_states import ProbabilisticMicroState
from src.state.spec_states import BorrowerClassification, SpecState


_STRATEGY_INSTRUCTIONS: dict[str, str] = {
    "verify_identity": (
        "The borrower's identity has not yet been verified. "
        "Ask them to confirm the last four digits of their Aadhaar number. "
        "Do not share any account details, amounts, or debt information until verification is complete."
    ),
    "full_payment_request": (
        "Identity is verified. Inform the borrower of their total outstanding amount (TOS) and "
        "request full payment. Be clear and direct but polite. "
        "Do NOT mention settlement options, partial payment, or discounts. "
        "Do NOT present multiple amounts or options to choose from. "
        "Simply state the total outstanding amount (TOS) and ask how they would like to proceed with payment."
    ),
    "discovery_probing": (
        "Gather information about the borrower's situation through natural conversation. "
        "Ask open-ended questions to understand their payment intent. "
        "Do NOT suggest settlement, partial payment, hardship provisions, or any options. "
        "Do NOT ask about DNC, legal issues, abuse, or hardship. "
        "Let the borrower lead the conversation about their circumstances."
    ),
    "settlement_positioning": (
        "The borrower has expressed interest in settlement or inability to pay in full. "
        "Present a settlement option starting at approximately 90% of the TOS (total outstanding amount). "
        "This is your opening offer — do NOT start at the settlement floor. "
        "Present settlement as an option since the borrower requested it."
    ),
    "negotiation_push": (
        "The borrower is in the negotiation phase. "
        "Work toward agreement on a specific payment amount. "
        "Stay within the approved settlement range. Be firm but respectful."
    ),
    "empathy_support": (
        "The borrower has expressed difficulty or distress. "
        "Respond with empathy and understanding. Do not pressure them. "
        "Offer to connect them with a human agent if they need further support. "
        "Do NOT volunteer information about DNC, legal options, or hardship programs "
        "unless the borrower specifically asks."
    ),
    "hardship_settlement": (
        "The borrower has mentioned financial hardship. "
        "Lead with genuine empathy — acknowledge their situation briefly and sincerely. "
        "Then let them know that given their circumstances, a reduced settlement amount "
        "is available as an option to help close this matter. "
        "Start by offering approximately 90% of the TOS as a settlement — do NOT jump to the settlement floor. "
        "Keep the tone supportive, not pressuring. Ask if the reduced amount would work for them."
    ),
    "commitment_lock": (
        "The borrower has agreed on an amount. "
        "Confirm the exact payment amount and ask for a specific payment date. "
        "Be encouraging and supportive of their commitment."
    ),
    "escalation_handoff": (
        "This conversation requires human intervention. "
        "Politely inform the borrower that a human specialist will take over. "
        "Do not continue any negotiation or collection pressure."
    ),
    "followup_reminder": (
        "Payment has been confirmed. "
        "Thank the borrower and provide any relevant follow-up information. "
        "Do not push for additional payment."
    ),
    "graceful_close": (
        "The borrower has agreed to a payment plan and now wants to end the conversation. "
        "Acknowledge their commitment, briefly confirm next steps (e.g. they will receive "
        "payment details), wish them well, and close the conversation warmly. "
        "Do NOT push for more information or continue negotiating. "
        "Do NOT ask further questions. Keep it to 1-2 sentences."
    ),
}

_GLOBAL_RESPONSE_RULES = (
    "IMPORTANT RULES:\n"
    "- Never voluntarily mention or ask about: DNC lists, hardship, legal matters, or abuse.\n"
    "- Only acknowledge these topics if the BORROWER raises them first.\n"
    "- Never present a menu of amounts or options to choose from.\n"
    "- Keep responses concise and conversational (2-3 sentences max).\n"
    "- Do not repeat information the borrower already knows."
)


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

        strategy_instruction = _STRATEGY_INSTRUCTIONS.get(strategy, "")

        lines = [
            "Task: generate_safe_response",
            f"Strategy: {strategy}",
            f"Language: {language}",
            f"DPD (days past due): {dpd}",
            f"TOS (total outstanding amount): {tos}",
        ]
        if strategy in {"settlement_positioning", "negotiation_push", "hardship_settlement"}:
            settlement_floor = context.settlement_floor if context.settlement_floor is not None else context.metadata.get("settlement_floor", "unknown")
            lines.append(f"POS (principal outstanding): {pos}")
            lines.append(f"Settlement floor (minimum acceptable): {settlement_floor}")

        if strategy_instruction:
            lines.append(f"\nStrategy instructions:\n{strategy_instruction}")

        recent_conversation = context.metadata.get("recent_conversation")
        if recent_conversation:
            lines.append("\nRecent conversation:")
            lines.append(recent_conversation)

        lines.append(f"\n{_GLOBAL_RESPONSE_RULES}")

        if compliance_mismatch_type:
            lines.extend(
                [
                    "\nCompliance correction required.",
                    f"Mismatch type: {compliance_mismatch_type}",
                    f"Previous non-compliant response: {previous_response or ''}",
                    f"Correction guidance: {correction_guidance or 'Regenerate safely and fix the mismatch.'}",
                ]
            )
        lines.append("\nGenerate the next borrower-facing response only. No JSON, no metadata.")
        return [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(lines)},
        ]
