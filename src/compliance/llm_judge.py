"""LLM adjudication boundary for ambiguous compliance cases."""

from __future__ import annotations

from dataclasses import dataclass

from src.compliance.embedding_layer import EmbeddingScores
from src.integrations.ollama_client import DEFAULT_QWEN_LLM_MODEL, OllamaGenerateClient
from src.nlp.json_output import parse_json_object
from src.nlp.llm_client import LLMClient


COMPLIANCE_JUDGE_MODEL = DEFAULT_QWEN_LLM_MODEL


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
        self.llm_client = llm_client or OllamaGenerateClient(model=model_name)

    def judge(self, text: str, scores: EmbeddingScores) -> JudgeDecision:
        """Return violation/not_violation/unclear for ambiguous cases."""
        payload = parse_json_object(self.llm_client.generate(_judge_prompt(text, scores)))
        verdict = str(payload.get("verdict", "unclear"))
        if verdict not in {"violation", "not_violation", "unclear"}:
            verdict = "unclear"
        return JudgeDecision(
            verdict=verdict,
            rationale=str(payload.get("rationale", "Qwen compliance judge output.")),
        )


def _judge_prompt(text: str, scores: EmbeddingScores) -> str:
    """Build a JSON-only compliance judge prompt."""
    return "\n".join(
        [
            "Judge whether this borrower message contains a compliance trigger.",
            "Return only JSON with keys: verdict, rationale.",
            "Allowed verdicts: violation, not_violation, unclear.",
            "Compliance triggers: do-not-contact, legal threat, abuse/harassment, severe hardship.",
            f"Embedding scores: dnc={scores.dnc}, legal_threat={scores.legal_threat}, "
            f"abuse={scores.abuse}, severe_hardship={scores.severe_hardship}",
            f"Borrower message: {text}",
        ]
    )
