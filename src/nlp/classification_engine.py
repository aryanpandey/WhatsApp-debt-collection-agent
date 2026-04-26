"""Borrower intent classification via BiLSTM model."""

from __future__ import annotations

from pathlib import Path

from src.domain.models import BorrowerMessage, ClassificationResult, ConversationContext
from src.nlp.bilstm_classifier import BiLSTMIntentClassifier
from src.state.spec_states import BorrowerClassification, ConfidenceLevel

_ALLOWED_LABELS = {label.value for label in BorrowerClassification}
_ALLOWED_CONFIDENCE = {level.value for level in ConfidenceLevel}

_DEFAULT_ARTIFACTS_DIR = Path("experiments/outputs/bilstm_intent")
_DEFAULT_CHECKPOINT = "model_epoch_150.pt"


class ClassificationEngine:
    """Classifies borrower message into one spec-supported intent label
    using a lightweight BiLSTM model with a sliding conversation window."""

    def __init__(
        self,
        bilstm_classifier: BiLSTMIntentClassifier | None = None,
        *,
        artifacts_dir: str | Path = _DEFAULT_ARTIFACTS_DIR,
        checkpoint_name: str = _DEFAULT_CHECKPOINT,
    ) -> None:
        """Load the BiLSTM intent classifier.

        Pass a pre-constructed *bilstm_classifier* for testing or
        dependency-injection; otherwise one is built from the artifact
        directory on disk.
        """
        self._classifier = bilstm_classifier or BiLSTMIntentClassifier(
            artifacts_dir=artifacts_dir,
            checkpoint_name=checkpoint_name,
        )

    def classify(self, message: BorrowerMessage, context: ConversationContext) -> ClassificationResult:
        """Return intent classification and confidence for the given message.

        Builds a sliding conversation window from recent turns stored in
        ``context.metadata["conversation_window"]`` (populated by the
        orchestrator) and appends the current borrower message before
        passing the full window to the BiLSTM classifier.
        """
        window = _build_full_window(message, context)

        prediction = self._classifier.predict(
            text=message.text,
            spec_state=context.spec_state,
            conversation_window=window,
        )

        label = prediction.label
        confidence = prediction.confidence

        if label not in _ALLOWED_LABELS:
            label = BorrowerClassification.UNCLEAR.value
        if confidence not in _ALLOWED_CONFIDENCE:
            confidence = ConfidenceLevel.LOW.value

        return ClassificationResult(
            label=label,
            confidence=confidence,
            rationale=f"BiLSTM prediction (p={prediction.max_probability:.2f})",
        )

    def classify_for_recovery(self, message: BorrowerMessage, context: ConversationContext) -> ClassificationResult:
        """Run a fallback classification strategy for noisy or ambiguous text."""
        return self.classify(message, context)


def _build_full_window(
    message: BorrowerMessage,
    context: ConversationContext,
) -> list[dict[str, str]]:
    """Combine prior conversation turns with the current borrower message.

    The orchestrator populates ``context.metadata["conversation_window"]``
    with agent/borrower messages from recent turns.  This function appends
    the current (not-yet-persisted) borrower message so the BiLSTM sees the
    complete sliding window.
    """
    prior: list[dict[str, str]] = list(context.metadata.get("conversation_window", []))
    prior.append({"role": "borrower", "text": message.text})
    return prior
