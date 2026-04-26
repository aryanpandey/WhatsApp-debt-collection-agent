"""Probabilistic micro-state inference via Qwen/Ollama."""

from __future__ import annotations

from src.domain.models import BorrowerMessage, ConversationContext
from src.integrations.ollama_client import AGENT_SYSTEM_PROMPT, OllamaGenerateClient
from src.nlp.json_output import parse_json_object
from src.nlp.llm_client import LLMClient
from src.state.micro_states import MicroStateBeliefUpdater, ProbabilisticMicroState


class MicroStateEngine:
    """Infers negotiation micro-state from message, history, and metadata."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        updater: MicroStateBeliefUpdater | None = None,
    ) -> None:
        """Configure the Qwen/Ollama client and temporal belief smoothing."""
        self.llm_client = llm_client or OllamaGenerateClient()
        self.updater = updater or MicroStateBeliefUpdater()

    def infer(self, message: BorrowerMessage, context: ConversationContext) -> ProbabilisticMicroState:
        """Infer full probabilistic micro-state dimensions for current turn."""
        messages = _micro_state_messages(message, context)
        payload = parse_json_object(self.llm_client.chat(messages))
        likelihood = ProbabilisticMicroState.from_likelihoods(
            atp=_distribution(payload, "atp"),
            wtp=_distribution(payload, "wtp"),
            trust=_distribution(payload, "trust"),
            cooperation=_distribution(payload, "cooperation"),
            urgency=_distribution(payload, "urgency"),
            phase=_distribution(payload, "phase"),
            updated_at=message.received_at,
        )
        previous = _previous_micro_state(context)
        strong_signal = bool(payload.get("strong_signal", False))
        return self.updater.update(
            prior=previous,
            likelihood=likelihood,
            strong_signal=strong_signal,
            updated_at=message.received_at,
        )

    def smooth_with_history(
        self,
        current: ProbabilisticMicroState,
        previous: ProbabilisticMicroState | None,
    ) -> ProbabilisticMicroState:
        """Apply temporal smoothing to reduce unstable micro-state flips."""
        return self.updater.update(prior=previous, likelihood=current)


def _previous_micro_state(context: ConversationContext) -> ProbabilisticMicroState | None:
    """Read previous probabilistic micro-state from context metadata when available."""
    previous = context.metadata.get("previous_micro_state")
    return previous if isinstance(previous, ProbabilisticMicroState) else None


def _distribution(payload: dict, key: str) -> dict[str, float]:
    """Extract one probability distribution from Qwen JSON output."""
    value = payload.get(key)
    if not isinstance(value, dict):
        return {}
    return {str(label): float(score) for label, score in value.items()}


def _micro_state_messages(message: BorrowerMessage, context: ConversationContext) -> list[dict[str, str]]:
    """Build chat messages for micro-state inference."""
    safe_metadata = {
        k: v
        for k, v in context.metadata.items()
        if k != "previous_micro_state" and isinstance(v, (str, int, float, bool, type(None)))
    }
    user_content = "\n".join(
        [
            "Task: infer_micro_state_signal",
            "Return only JSON. Each dimension must be a probability distribution.",
            "Required keys: atp, wtp, trust, cooperation, urgency, phase, strong_signal.",
            "ATP labels: can_pay_full, can_pay_partial, cannot_pay, unknown.",
            "WTP labels: willing, hesitant, refusing, unknown.",
            "  - 'refusing' means the borrower refuses to engage or pay ANY amount at all.",
            "  - A borrower who cannot pay in full but is open to a settlement or partial "
            "payment is 'hesitant' or 'willing', NOT 'refusing'.",
            "Trust labels: high, medium, low.",
            "Cooperation labels: cooperative, evasive, hostile.",
            "  - 'hostile' means aggressive, threatening, or abusive behavior.",
            "  - A borrower who expresses hardship or asks for alternatives is 'cooperative', NOT 'hostile'.",
            "Urgency labels: high, medium, low.",
            "Phase labels: discovery, alignment, negotiation, commitment.",
            f"Spec state: {context.spec_state}",
            f"Metadata: {safe_metadata}",
            f"Borrower message: {message.text}",
        ]
    )
    return [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
