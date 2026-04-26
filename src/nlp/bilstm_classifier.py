"""BiLSTM borrower-intent classifier for production inference."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

_DEFAULT_ARTIFACTS_DIR = Path("experiments/outputs/bilstm_intent")
_DEFAULT_CHECKPOINT = "model_epoch_150.pt"
_TOKEN_RE = re.compile(r"[\w']+", flags=re.UNICODE)
_PAD_IDX = 0
_WINDOW_SIZE = 6


@dataclass(frozen=True, slots=True)
class IntentPrediction:
    """Single intent prediction from the BiLSTM classifier."""

    label: str
    confidence: str
    max_probability: float
    probabilities: dict[str, float]


class _BiLSTMModel(nn.Module):
    """Bidirectional LSTM text classifier (architecture mirrors training script)."""

    def __init__(
        self,
        *,
        vocab_size: int,
        num_labels: int,
        embedding_dim: int,
        hidden_dim: int,
        lstm_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=_PAD_IDX)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 4, num_labels)

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(token_ids)
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False,
        )
        packed_output, _ = self.lstm(packed)
        output, _ = pad_packed_sequence(
            packed_output, batch_first=True, total_length=token_ids.size(1),
        )
        mask = (token_ids != _PAD_IDX).unsqueeze(-1)
        masked_output = output.masked_fill(~mask, 0.0)
        mean_pool = masked_output.sum(dim=1) / lengths.clamp(min=1).unsqueeze(-1)
        max_pool = output.masked_fill(~mask, -1e9).max(dim=1).values
        pooled = torch.cat([mean_pool, max_pool], dim=1)
        return self.classifier(self.dropout(pooled))


class BiLSTMIntentClassifier:
    """Loads a trained BiLSTM checkpoint and runs sliding-window inference.

    Artifacts expected in *artifacts_dir*:
      - ``<checkpoint>``    – PyTorch checkpoint with ``model_state_dict`` and ``config``
      - ``tokenizer.json``  – ``{"vocab": {token: id, ...}}``
      - ``label_map.json``  – ``{"id_to_label": [...], "label_to_id": {...}}``
      - ``config.json``     – training hyperparameters (``max_length``, ``include_spec_state``, …)
    """

    def __init__(
        self,
        artifacts_dir: str | Path = _DEFAULT_ARTIFACTS_DIR,
        checkpoint_name: str = _DEFAULT_CHECKPOINT,
    ) -> None:
        artifacts_dir = Path(artifacts_dir)
        config = _load_json(artifacts_dir / "config.json")
        label_map = _load_json(artifacts_dir / "label_map.json")
        tokenizer_meta = _load_json(artifacts_dir / "tokenizer.json")

        self._vocab: dict[str, int] = tokenizer_meta["vocab"]
        self._unk_id: int = self._vocab.get("<unk>", 1)
        self._id_to_label: list[str] = label_map["id_to_label"]
        self._max_length: int = int(config.get("max_length", 96))
        self._include_spec_state: bool = bool(config.get("include_spec_state", True))

        checkpoint = torch.load(
            artifacts_dir / checkpoint_name,
            map_location="cpu",
            weights_only=True,
        )
        ckpt_config = checkpoint["config"]

        self._device = torch.device("cpu")
        self._model = _BiLSTMModel(
            vocab_size=checkpoint["vocab_size"],
            num_labels=len(self._id_to_label),
            embedding_dim=int(ckpt_config["embedding_dim"]),
            hidden_dim=int(ckpt_config["hidden_dim"]),
            lstm_layers=int(ckpt_config["lstm_layers"]),
            dropout=float(ckpt_config["dropout"]),
        )
        self._model.load_state_dict(checkpoint["model_state_dict"])
        self._model.to(self._device)
        self._model.eval()

    @torch.no_grad()
    def predict(
        self,
        text: str,
        spec_state: str = "",
        conversation_window: list[dict[str, str]] | None = None,
    ) -> IntentPrediction:
        """Classify a borrower message using the sliding conversation window.

        *conversation_window* is a list of ``{"role": "agent"|"borrower",
        "text": "..."}`` dicts in chronological order.  The last 6 entries
        are kept and formatted with ``agent_N`` / ``borrower_N`` prefixes to
        match the BiLSTM training input.  When *conversation_window* is
        ``None`` or empty, *text* alone is used as a single-turn fallback.
        """
        input_text = _build_window_text(text, conversation_window)
        if self._include_spec_state and spec_state:
            input_text = f"state_{spec_state} {input_text}"

        tokens = _tokenize(input_text)[: self._max_length]
        if not tokens:
            tokens = ["<unk>"]
        ids = [self._vocab.get(tok, self._unk_id) for tok in tokens]

        token_ids = torch.tensor([ids], dtype=torch.long, device=self._device)
        lengths = torch.tensor([len(ids)], dtype=torch.long, device=self._device)

        logits = self._model(token_ids, lengths)
        probs = torch.softmax(logits, dim=1).squeeze(0).tolist()

        top_idx = max(range(len(probs)), key=probs.__getitem__)
        label = self._id_to_label[top_idx]
        max_prob = probs[top_idx]
        confidence = _confidence_from_probability(max_prob)

        return IntentPrediction(
            label=label,
            confidence=confidence,
            max_probability=max_prob,
            probabilities=dict(zip(self._id_to_label, probs, strict=True)),
        )


def _build_window_text(
    current_text: str,
    conversation_window: list[dict[str, str]] | None,
) -> str:
    """Format conversation window matching the training script's ``window_text()``.

    Takes the last 6 messages from *conversation_window* (which should
    already include the current borrower message as the final entry) and
    produces: ``agent_1 <text> borrower_2 <text> agent_3 <text> ...``

    Falls back to *current_text* when no window is available.
    """
    if not conversation_window:
        return current_text

    recent = conversation_window[-_WINDOW_SIZE:]
    parts: list[str] = []
    for index, msg in enumerate(recent):
        role = msg.get("role", "borrower")
        prefix = "agent" if role in ("agent", "bot") else "borrower"
        text = str(msg.get("text", "")).strip()
        if text:
            parts.append(f"{prefix}_{index + 1} {text}")
    return " ".join(parts) if parts else current_text


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower().strip())


def _confidence_from_probability(prob: float) -> str:
    if prob >= 0.75:
        return "high"
    if prob >= 0.45:
        return "medium"
    return "low"


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)
