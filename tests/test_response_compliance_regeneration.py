"""Unit tests for compliance-aware response regeneration."""

from __future__ import annotations

from src.domain.models import ConversationContext
from src.nlp.response_generator import ResponseComplianceReviewer, ResponseGenerator
from src.state.spec_states import SpecState


class FakeLLMClient:
    """Deterministic fake LLM that records prompts."""

    def __init__(self, outputs: list[str]) -> None:
        self.outputs = outputs
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        """Return the next configured output."""
        self.prompts.append(prompt)
        return self.outputs.pop(0)


def context(**metadata) -> ConversationContext:
    """Create response-generation context."""
    return ConversationContext(
        conversation_id="c1",
        borrower_id="b1",
        spec_state="verification",
        execution_state="response_generation_pending",
        micro_state=None,
        pos=50000,
        tos=65000,
        settlement_floor=30000,
        metadata=metadata,
    )


def test_response_regenerates_when_language_mismatch_is_detected() -> None:
    llm = FakeLLMClient(
        [
            "Please confirm your registered phone number.",
            "Kripya apna registered phone number confirm karein.",
        ]
    )
    generator = ResponseGenerator(llm)

    plan = generator.generate(
        context=context(preferred_language="hinglish"),
        spec_state=SpecState.VERIFICATION,
        micro_state=None,
        strategy="verify_identity",
    )

    assert plan.message_text == "Kripya apna registered phone number confirm karein."
    assert plan.regenerated_for_compliance
    assert plan.compliance_mismatch_type == "language_mismatch"
    assert len(llm.prompts) == 2
    assert "Mismatch type: language_mismatch" in llm.prompts[1]
    assert "Previous non-compliant response: Please confirm your registered phone number." in llm.prompts[1]


def test_response_does_not_regenerate_when_compliance_review_passes() -> None:
    llm = FakeLLMClient(["Please confirm your registered phone number."])
    generator = ResponseGenerator(llm)

    plan = generator.generate(
        context=context(preferred_language="english"),
        spec_state=SpecState.VERIFICATION,
        micro_state=None,
        strategy="verify_identity",
    )

    assert plan.message_text == "Please confirm your registered phone number."
    assert not plan.regenerated_for_compliance
    assert plan.compliance_mismatch_type is None
    assert len(llm.prompts) == 1


def test_reviewer_detects_amount_before_verification() -> None:
    mismatch = ResponseComplianceReviewer().review(
        response_text="Your outstanding amount is INR 50,000.",
        context=context(preferred_language="english", identity_verified=False),
        strategy="verify_identity",
    )

    assert mismatch is not None
    assert mismatch.mismatch_type == "sensitive_detail_before_verification"


def test_reviewer_detects_missing_escalation_handoff() -> None:
    mismatch = ResponseComplianceReviewer().review(
        response_text="Can you pay by Friday?",
        context=context(preferred_language="english"),
        strategy="escalation_handoff",
    )

    assert mismatch is not None
    assert mismatch.mismatch_type == "missing_escalation_handoff"
