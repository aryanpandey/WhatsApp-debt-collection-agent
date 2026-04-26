"""Unit tests for Block 5 NLP inference components."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from src.domain.models import BorrowerMessage, ConversationContext
from src.nlp.classification_engine import ClassificationEngine
from src.nlp.language_detector import LanguageDetector
from src.nlp.micro_state_engine import MicroStateEngine
from src.state.micro_states import ProbabilisticMicroState


class FakeLLMClient:
    """Fake Qwen client returning a fixed JSON payload."""

    def __init__(self, output: str) -> None:
        self.output = output
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        """Return configured output and record prompt."""
        self.prompts.append(prompt)
        return self.output

    def chat(self, messages: list[dict[str, str]]) -> str:
        """Return configured output and record the user message content."""
        user_content = messages[-1]["content"] if messages else ""
        self.prompts.append(user_content)
        return self.output


@pytest.fixture
def context() -> ConversationContext:
    """Create a minimal inference context."""
    return ConversationContext(
        conversation_id="c1",
        borrower_id="b1",
        spec_state="intent_asked",
        execution_state="classification_pending",
        micro_state=None,
        pos=50000,
        tos=65000,
        settlement_floor=30000,
        metadata={"dpd": 62},
    )


def message(text: str) -> BorrowerMessage:
    """Create a borrower message."""
    return BorrowerMessage(
        conversation_id="c1",
        borrower_id="b1",
        text=text,
        received_at=datetime(2026, 4, 24, tzinfo=UTC),
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I want a settlement with reduced amount", "wants_settlement"),
        ("I want full closure and can pay full amount", "wants_closure"),
        ("I cannot pay because I lost my job", "hardship"),
        ("This is not my loan, wrong amount", "disputes"),
        ("I will not pay this", "refuses"),
        ("I need time until next week", "asks_time"),
    ],
)
def test_classification_engine_detects_spec_labels(
    context: ConversationContext,
    text: str,
    expected: str,
) -> None:
    llm = FakeLLMClient(
        f'{{"label": "{expected}", "confidence": "high", "rationale": "model inferred label"}}'
    )
    result = ClassificationEngine(llm).classify(message(text), context)

    assert result.label == expected
    assert result.confidence == "high"
    assert "Allowed labels" in llm.prompts[0]


def test_classification_recovery_detects_verification_like_details(context: ConversationContext) -> None:
    result = ClassificationEngine(
        FakeLLMClient('{"label": "unclear", "confidence": "medium", "rationale": "verification detail"}')
    ).classify_for_recovery(message("My number ends with 4523"), context)

    assert result.label == "unclear"
    assert result.confidence == "medium"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I can pay tomorrow", "english"),
        ("Haan ji, main kal payment kar sakta hun", "hinglish"),
        ("Aap mujhe kal call karein", "romanized_hindi"),
        ("मैं कल भुगतान कर सकता हूं", "hindi"),
    ],
)
def test_language_detector_identifies_available_data_languages(
    context: ConversationContext,
    text: str,
    expected: str,
) -> None:
    llm = FakeLLMClient(f'{{"language": "{expected}"}}')
    assert LanguageDetector(llm).detect_preferred_language(message(text), context) == expected
    assert "Allowed languages" in llm.prompts[0]


def test_language_detector_respects_metadata_language(context: ConversationContext) -> None:
    context.metadata["language"] = "hinglish"

    llm = FakeLLMClient('{"language": "english"}')
    assert LanguageDetector(llm).detect_preferred_language(message("plain english text"), context) == "hinglish"
    assert llm.prompts == []


def test_micro_state_engine_infers_settlement_candidate(context: ConversationContext) -> None:
    state = MicroStateEngine(FakeLLMClient(_micro_state_json(strong_signal=False))).infer(
        message("Yes, I can pay a reduced settlement amount"),
        context,
    )

    assert state.probability("atp", "can_pay_partial") >= 0.5
    assert state.probability("wtp", "willing") >= 0.4
    assert state.probability("trust", "high") > state.probability("trust", "low")
    assert state.probability("urgency", "medium") >= 0.5


def test_micro_state_engine_strong_refusal_shifts_belief_quickly(context: ConversationContext) -> None:
    previous = ProbabilisticMicroState.from_likelihoods(
        atp={"can_pay_partial": 1.0},
        wtp={"willing": 1.0},
        trust={"high": 1.0},
        cooperation={"cooperative": 1.0},
        urgency={"medium": 1.0},
        phase={"discovery": 1.0},
    )
    context.metadata["previous_micro_state"] = previous

    state = MicroStateEngine(FakeLLMClient(_micro_state_json(refusing=True, strong_signal=True))).infer(
        message("I refuse and will not pay this fraud loan"),
        context,
    )

    assert state.meta is not None
    assert state.meta.strong_signal
    assert state.meta.alpha == 0.2
    assert state.probability("wtp", "refusing") > state.probability("wtp", "willing")
    assert state.probability("trust", "low") > state.probability("trust", "high")


def test_micro_state_smoothing_uses_default_alpha() -> None:
    previous = ProbabilisticMicroState.from_likelihoods(
        atp={"can_pay_partial": 1.0},
        wtp={"willing": 1.0},
        trust={"medium": 1.0},
        cooperation={"cooperative": 1.0},
        urgency={"medium": 1.0},
        phase={"discovery": 1.0},
    )
    current = ProbabilisticMicroState.from_likelihoods(
        atp={"unknown": 1.0},
        wtp={"unknown": 1.0},
        trust={"medium": 1.0},
        cooperation={"evasive": 1.0},
        urgency={"medium": 1.0},
        phase={"discovery": 1.0},
    )

    smoothed = MicroStateEngine().smooth_with_history(current=current, previous=previous)

    assert smoothed.meta is not None
    assert smoothed.meta.alpha == 0.6
    assert smoothed.probability("wtp", "willing") > smoothed.probability("wtp", "unknown")


def _micro_state_json(*, refusing: bool = False, strong_signal: bool) -> str:
    """Return fake Qwen micro-state JSON."""
    if refusing:
        return """
        {
          "atp": {"can_pay_full": 0.03, "can_pay_partial": 0.07, "cannot_pay": 0.12, "unknown": 0.78},
          "wtp": {"willing": 0.02, "hesitant": 0.08, "refusing": 0.82, "unknown": 0.08},
          "trust": {"high": 0.02, "medium": 0.18, "low": 0.80},
          "cooperation": {"cooperative": 0.04, "evasive": 0.16, "hostile": 0.80},
          "urgency": {"high": 0.35, "medium": 0.55, "low": 0.10},
          "phase": {"discovery": 0.70, "alignment": 0.18, "negotiation": 0.08, "commitment": 0.04},
          "strong_signal": true
        }
        """
    return f"""
    {{
      "atp": {{"can_pay_full": 0.08, "can_pay_partial": 0.72, "cannot_pay": 0.08, "unknown": 0.12}},
      "wtp": {{"willing": 0.72, "hesitant": 0.15, "refusing": 0.03, "unknown": 0.10}},
      "trust": {{"high": 0.55, "medium": 0.35, "low": 0.10}},
      "cooperation": {{"cooperative": 0.72, "evasive": 0.20, "hostile": 0.08}},
      "urgency": {{"high": 0.35, "medium": 0.55, "low": 0.10}},
      "phase": {{"discovery": 0.70, "alignment": 0.18, "negotiation": 0.08, "commitment": 0.04}},
      "strong_signal": {str(strong_signal).lower()}
    }}
    """
