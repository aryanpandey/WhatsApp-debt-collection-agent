"""Borrower intent classification via Qwen/Ollama."""

from __future__ import annotations

from src.domain.models import BorrowerMessage, ClassificationResult, ConversationContext
from src.integrations.ollama_client import OllamaGenerateClient
from src.nlp.json_output import parse_json_object
from src.nlp.llm_client import LLMClient
from src.state.spec_states import BorrowerClassification, ConfidenceLevel


_ALLOWED_LABELS = {label.value for label in BorrowerClassification}
_ALLOWED_CONFIDENCE = {level.value for level in ConfidenceLevel}


class ClassificationEngine:
    """Classifies borrower message into one spec-supported intent label."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        """Bind the Qwen/Ollama generation client."""
        self.llm_client = llm_client or OllamaGenerateClient()

    def classify(self, message: BorrowerMessage, context: ConversationContext) -> ClassificationResult:
        """Return intent classification and confidence for the given message."""
        payload = parse_json_object(self.llm_client.generate(_classification_prompt(message, context)))
        label = str(payload.get("label", BorrowerClassification.UNCLEAR.value))
        confidence = str(payload.get("confidence", ConfidenceLevel.LOW.value))
        if label not in _ALLOWED_LABELS:
            label = BorrowerClassification.UNCLEAR.value
        if confidence not in _ALLOWED_CONFIDENCE:
            confidence = ConfidenceLevel.LOW.value
        return ClassificationResult(
            label=label,
            confidence=confidence,
            rationale=str(payload.get("rationale", "Qwen classification output.")),
        )

    def classify_for_recovery(self, message: BorrowerMessage, context: ConversationContext) -> ClassificationResult:
        """Run a fallback classification strategy for noisy or ambiguous text."""
        return self.classify(message, context)


def _classification_prompt(message: BorrowerMessage, context: ConversationContext) -> str:
    """Build a JSON-only classification prompt."""
    return "\n".join(
        [
            "Classify the borrower message for a debt-resolution agent.",
            "Return only JSON with keys: label, confidence, rationale.",
            "Allowed labels: unclear, wants_settlement, wants_closure, refuses, disputes, hardship, asks_time.",
            "Allowed confidence values: high, medium, low.",
            f"Spec state: {context.spec_state}",
            f"Borrower message: {message.text}",
        ]
    )
