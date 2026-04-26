"""Borrower intent classification via Qwen/Ollama."""

from __future__ import annotations

from src.domain.models import BorrowerMessage, ClassificationResult, ConversationContext
from src.integrations.ollama_client import AGENT_SYSTEM_PROMPT, OllamaGenerateClient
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
        messages = _classification_messages(message, context)
        payload = parse_json_object(self.llm_client.chat(messages))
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


def _classification_messages(message: BorrowerMessage, context: ConversationContext) -> list[dict[str, str]]:
    """Build chat messages matching the SFT training format for classification."""
    language = context.metadata.get("preferred_language", context.metadata.get("language", "unknown"))
    user_content = "\n".join(
        [
            "Task: classify_borrower_intent",
            f"Spec state context: {context.spec_state}",
            f"Language: {language}",
            "Allowed labels: unclear, wants_settlement, wants_closure, refuses, disputes, hardship, asks_time.",
            "Allowed confidence values: high, medium, low.",
            f"Borrower message: {message.text}",
            "Return only JSON with keys: label, confidence, rationale.",
        ]
    )
    return [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
