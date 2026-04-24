"""Language detection via Qwen/Ollama."""

from __future__ import annotations

from src.domain.models import BorrowerMessage, ConversationContext
from src.integrations.ollama_client import OllamaGenerateClient
from src.nlp.json_output import parse_json_object
from src.nlp.llm_client import LLMClient


class LanguageDetector:
    """Detects borrower preferred language for outbound response matching."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        """Bind the Qwen/Ollama generation client."""
        self.llm_client = llm_client or OllamaGenerateClient()

    def detect_preferred_language(
        self,
        message: BorrowerMessage,
        context: ConversationContext,
    ) -> str:
        """Return preferred response language code or locale tag."""
        metadata_language = context.metadata.get("language") or context.metadata.get("preferred_language")
        if metadata_language in {"english", "hindi", "hinglish", "romanized_hindi"}:
            return str(metadata_language)

        payload = parse_json_object(self.llm_client.generate(_language_prompt(message, context)))
        language = str(payload.get("language", "english"))
        if language not in {"english", "hindi", "hinglish", "romanized_hindi"}:
            return "english"
        return language


def _language_prompt(message: BorrowerMessage, context: ConversationContext) -> str:
    """Build a JSON-only language detection prompt."""
    return "\n".join(
        [
            "Detect the borrower's preferred response language.",
            "Return only JSON with key: language.",
            "Allowed languages: english, hindi, hinglish, romanized_hindi.",
            "Use hindi for Devanagari Hindi, romanized_hindi for Hindi in Latin script, "
            "and hinglish for mixed English + Hindi.",
            f"Conversation state: {context.spec_state}",
            f"Borrower message: {message.text}",
        ]
    )
