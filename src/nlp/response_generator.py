"""Strategy-aware response generation with compliance repair."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.domain.models import ConversationContext, ResponsePlan
from src.nlp.llm_client import LLMClient
from src.nlp.prompt_builder import PromptBuilder
from src.state.micro_states import ProbabilisticMicroState
from src.state.spec_states import BorrowerClassification, SpecState


@dataclass(frozen=True, slots=True)
class ComplianceMismatch:
    """Mismatch detected in an LLM-generated response."""

    mismatch_type: str
    guidance: str


class ResponseComplianceReviewer:
    """Reviews generated responses before they are sent to the borrower."""

    _ESCALATION_PHRASES = (
        "escalating",
        "human specialist",
        "human agent",
        "manual review",
    )

    def review(
        self,
        *,
        response_text: str,
        context: ConversationContext,
        strategy: str,
    ) -> ComplianceMismatch | None:
        """Return mismatch details when the generated response violates output constraints."""
        preferred_language = context.metadata.get("preferred_language")
        if preferred_language in {"hindi", "hinglish", "romanized_hindi"} and not _looks_indic_romanized(response_text):
            return ComplianceMismatch(
                mismatch_type="language_mismatch",
                guidance=(
                    "Regenerate in the borrower's preferred romanized Hindi/Hinglish. "
                    "Use simple conversational wording and keep compliance safeguards intact."
                ),
            )

        if strategy == "escalation_handoff" and not _contains_any(response_text, self._ESCALATION_PHRASES):
            return ComplianceMismatch(
                mismatch_type="missing_escalation_handoff",
                guidance="Regenerate with a clear, safe human handoff and no further negotiation pressure.",
            )

        if context.metadata.get("identity_verified") is False and _contains_sensitive_amount(response_text):
            return ComplianceMismatch(
                mismatch_type="sensitive_detail_before_verification",
                guidance=(
                    "Regenerate without mentioning outstanding, settlement, or payment amounts. "
                    "Ask only for safe identity verification."
                ),
            )

        return None


class ResponseGenerator:
    """Generates borrower-facing messages with compliance-safe tone and language."""

    def __init__(
        self,
        llm_client: LLMClient,
        prompt_builder: PromptBuilder | None = None,
        compliance_reviewer: ResponseComplianceReviewer | None = None,
    ) -> None:
        """Bind generation dependencies."""
        self.llm_client = llm_client
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.compliance_reviewer = compliance_reviewer or ResponseComplianceReviewer()

    def generate(
        self,
        context: ConversationContext,
        spec_state: SpecState,
        micro_state: ProbabilisticMicroState | None,
        strategy: str,
        classification: BorrowerClassification | None = None,
    ) -> ResponsePlan:
        """Generate outbound response text and response metadata."""
        prompt = self.prompt_builder.build_response_prompt(
            context=context,
            spec_state=spec_state,
            classification=classification,
            micro_state=micro_state,
            strategy=strategy,
        )
        draft = self.llm_client.generate(prompt).strip()
        mismatch = self.compliance_reviewer.review(
            response_text=draft,
            context=context,
            strategy=strategy,
        )
        if mismatch is None:
            return ResponsePlan(
                language=context.metadata.get("preferred_language", "english"),
                style_guardrails=["compliance_review_passed"],
                message_text=draft,
            )

        repair_prompt = self.prompt_builder.build_response_prompt(
            context=context,
            spec_state=spec_state,
            classification=classification,
            micro_state=micro_state,
            strategy=strategy,
            compliance_mismatch_type=mismatch.mismatch_type,
            previous_response=draft,
            correction_guidance=mismatch.guidance,
        )
        repaired = self.llm_client.generate(repair_prompt).strip()
        return ResponsePlan(
            language=context.metadata.get("preferred_language", "english"),
            style_guardrails=["compliance_review_failed", "regenerated_with_compliance_feedback"],
            message_text=repaired,
            regenerated_for_compliance=True,
            compliance_mismatch_type=mismatch.mismatch_type,
        )

    def generate_empathy_response(
        self,
        context: ConversationContext,
        reason: str,
    ) -> ResponsePlan:
        """Generate empathy-first response for hardship-sensitive situations."""
        prompt = "\n".join(
            [
                "Generate an empathy-first debt-resolution response.",
                f"Conversation id: {context.conversation_id}",
                f"Reason: {reason}",
                "Do not pressure the borrower. Offer human support if appropriate.",
            ]
        )
        text = self.llm_client.generate(prompt).strip()
        return ResponsePlan(
            language=context.metadata.get("preferred_language", "english"),
            style_guardrails=["empathy_first", "no_pressure"],
            message_text=text,
        )


def _looks_indic_romanized(text: str) -> bool:
    """Detect romanized Hindi/Hinglish markers in generated text."""
    markers = {
        "aap",
        "apka",
        "aapka",
        "ji",
        "hai",
        "hain",
        "kya",
        "kripya",
        "dhanyavaad",
        "samajh",
        "kar",
        "karein",
        "nahi",
    }
    tokens = set(re.findall(r"[a-zA-Z]+", text.casefold()))
    return bool(tokens & markers)


def _contains_sensitive_amount(text: str) -> bool:
    """Detect account/payment amount disclosure."""
    lowered = text.casefold()
    if "₹" in text or "inr" in lowered or "rs." in lowered or "rs " in lowered:
        return True
    return bool(re.search(r"\b\d{2,}(?:,\d{2,3})+\b", text))


def _contains_any(text: str, phrases: tuple[str, ...]) -> bool:
    """Return whether text contains any phrase."""
    lowered = text.casefold()
    return any(phrase in lowered for phrase in phrases)
