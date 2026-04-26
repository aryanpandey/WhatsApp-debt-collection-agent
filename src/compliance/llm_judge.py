"""LLM adjudication boundary for ambiguous compliance cases."""

from __future__ import annotations

from dataclasses import dataclass

from src.compliance.embedding_layer import EmbeddingScores
from src.integrations.ollama_client import (
    DEFAULT_JUDGE_LLM_MODEL,
    JUDGE_SYSTEM_PROMPT,
    OllamaGenerateClient,
)
from src.nlp.json_output import parse_json_object
from src.nlp.llm_client import LLMClient


COMPLIANCE_JUDGE_MODEL = DEFAULT_JUDGE_LLM_MODEL


@dataclass(slots=True)
class JudgeDecision:
    """Final adjudication for an ambiguous compliance case."""

    verdict: str
    rationale: str


class ComplianceJudge:
    """Resolves ambiguous compliance signals with targeted prompts."""

    def __init__(
        self,
        *,
        model_name: str = COMPLIANCE_JUDGE_MODEL,
        llm_client: LLMClient | None = None,
    ) -> None:
        """Configure the Qwen/Ollama judge boundary."""
        self.model_name = model_name
        self.llm_client = llm_client or OllamaGenerateClient(
            model=model_name,
            system_prompt=JUDGE_SYSTEM_PROMPT,
        )

    def judge(self, text: str, scores: EmbeddingScores) -> JudgeDecision:
        """Return violation/not_violation/unclear for ambiguous cases."""
        messages = _judge_messages(text, scores)
        payload = parse_json_object(self.llm_client.chat(messages))
        verdict = str(payload.get("verdict", "unclear"))
        if verdict not in {"violation", "not_violation", "unclear"}:
            verdict = "unclear"
        return JudgeDecision(
            verdict=verdict,
            rationale=str(payload.get("rationale", "Qwen compliance judge output.")),
        )


def _judge_messages(text: str, scores: EmbeddingScores) -> list[dict[str, str]]:
    """Build chat messages matching the SFT training format for judge compliance."""
    user_content = "\n".join(
        [
            "Task: judge_compliance_message",
            "Judge whether this borrower message contains a compliance trigger.",
            "Allowed risk flags: dnc, legal_threat, abuse, severe_hardship.",
            f"Embedding scores: dnc={scores.dnc}, legal_threat={scores.legal_threat}, "
            f"abuse={scores.abuse}, severe_hardship={scores.severe_hardship}",
            f"Borrower message: {text}",
            "Return JSON with keys: verdict, risk_flags, requires_escalation, rationale.",
        ]
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
