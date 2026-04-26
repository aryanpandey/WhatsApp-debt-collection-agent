"""Train and evaluate a BiLSTM borrower-intent classifier."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
    from torch.utils.data import DataLoader, Dataset
except ImportError as exc:  # pragma: no cover - exercised only when torch is absent.
    raise SystemExit(
        "PyTorch is required for this experiment. Install with: "
        'python -m pip install "torch>=2.0.0"'
    ) from exc

try:
    import fasttext as _ft
    import fasttext.util as _ft_util
except ImportError:
    _ft = None
    _ft_util = None


DEFAULT_INPUT = Path("experiments/datasets/borrower_intent_bilstm_seed.jsonl")
DEFAULT_OUTPUT_DIR = Path("experiments/outputs/bilstm_intent")
LABELS = [
    "unclear",
    "clear_response",
    "wants_settlement",
    "wants_closure",
    "refuses",
    "disputes",
    "hardship",
    "asks_time",
]
ESCALATION_LABELS = {"refuses", "disputes", "hardship"}
RESOLUTION_LABELS = {"wants_settlement", "wants_closure"}
TOKEN_RE = re.compile(r"[\w']+", flags=re.UNICODE)
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """BiLSTM training configuration."""

    max_vocab_size: int = 20000
    max_length: int = 192
    embedding_dim: int = 300
    hidden_dim: int = 128
    lstm_layers: int = 3
    dropout: float = 0.2
    batch_size: int = 64
    learning_rate: float = 1e-4
    epochs: int = 500
    patience: int = 50
    seed: int = 13
    include_spec_state: bool = True
    low_confidence_policy: str = "keep_top_label"


class IntentDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]]):
    """Torch dataset for borrower-intent rows."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        *,
        vocab: dict[str, int],
        label_to_id: dict[str, int],
        config: TrainConfig,
    ) -> None:
        self.rows = rows
        self.vocab = vocab
        self.label_to_id = label_to_id
        self.config = config

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        row = self.rows[index]
        ids = encode_row(row, self.vocab, self.config)
        label_id = self.label_to_id[str(row["label"])]
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(len(ids), dtype=torch.long),
            torch.tensor(label_id, dtype=torch.long),
            str(row["id"]),
        )


def load_fasttext_embeddings(
    model_path: str,
    vocab: dict[str, int],
) -> tuple[torch.Tensor, int]:
    """Build a pretrained embedding matrix from a FastText ``.bin`` model.

    Returns ``(weight_matrix, embedding_dim)``.  For every token in
    *vocab* the FastText model produces a vector — including OOV words,
    because FastText decomposes them into character n-grams.  The
    ``<pad>`` row (index 0) is kept as zeros.
    """
    if _ft is None:
        raise SystemExit(
            "The fasttext package is required for pretrained embeddings. "
            "Install with: python -m pip install fasttext-wheel"
        )
    print(f"loading fasttext model from {model_path} …", flush=True)
    ft_model = _ft.load_model(model_path)
    ft_dim = ft_model.get_dimension()
    matrix = torch.zeros(len(vocab), ft_dim)
    hits = 0
    for token, idx in vocab.items():
        if idx == 0:
            continue
        vec = ft_model.get_word_vector(token)
        matrix[idx] = torch.from_numpy(vec)
        if vec.any():
            hits += 1
    coverage = hits / max(len(vocab) - 1, 1) * 100
    print(
        f"fasttext: dim={ft_dim}  vocab coverage={hits}/{len(vocab)-1} "
        f"({coverage:.1f}%)",
        flush=True,
    )
    return matrix, ft_dim


class BiLSTMIntentModel(nn.Module):
    """Bidirectional LSTM text classifier."""

    def __init__(
        self,
        *,
        vocab_size: int,
        num_labels: int,
        embedding_dim: int,
        hidden_dim: int,
        lstm_layers: int,
        dropout: float,
        pretrained_embeddings: torch.Tensor | None = None,
        freeze_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding = nn.Embedding.from_pretrained(
                pretrained_embeddings, freeze=freeze_embeddings, padding_idx=0,
            )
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
        """Return label logits."""
        embedded = self.embedding(token_ids)
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.lstm(packed)
        output, _ = pad_packed_sequence(packed_output, batch_first=True, total_length=token_ids.size(1))
        mask = (token_ids != 0).unsqueeze(-1)
        masked_output = output.masked_fill(~mask, 0.0)
        mean_pool = masked_output.sum(dim=1) / lengths.clamp(min=1).unsqueeze(-1)
        max_pool = output.masked_fill(~mask, -1e9).max(dim=1).values
        pooled = torch.cat([mean_pool, max_pool], dim=1)
        return self.classifier(self.dropout(pooled))


def load_rows(path: Path) -> list[dict[str, Any]]:
    """Load JSONL rows."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_text(text: str) -> str:
    """Normalize text conservatively for intent classification."""
    return " ".join(text.lower().strip().split())


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase word-like tokens."""
    return TOKEN_RE.findall(normalize_text(text))


def row_text(row: dict[str, Any], *, include_spec_state: bool) -> str:
    """Build model input text from a row."""
    text = window_text(row)
    if not include_spec_state:
        return text
    return f"state_{row['spec_state']} {text}"


def window_text(row: dict[str, Any]) -> str:
    """Return the sliding window of up to six recent conversation messages.

    Supports both the new ``conversation_window`` format (list of
    ``{"role": ..., "text": ...}`` dicts with interleaved agent/borrower
    turns) and the legacy ``user_messages`` format (borrower-only list).
    """
    conv_window = row.get("conversation_window")
    if isinstance(conv_window, list) and conv_window:
        parts: list[str] = []
        for index, msg in enumerate(conv_window[-6:]):
            role = msg.get("role", "borrower")
            prefix = "agent" if role in ("agent", "bot") else "borrower"
            text = str(msg.get("text", "")).strip()
            if text:
                parts.append(f"{prefix}_{index + 1} {text}")
        if parts:
            return " ".join(parts)

    messages = row.get("user_messages")
    if isinstance(messages, list):
        window = [str(m).strip() for m in messages[-3:] if str(m).strip()]
        if window:
            return " ".join(f"user_turn_{i + 1} {m}" for i, m in enumerate(window))

    return str(row["text"])


def build_vocab(rows: list[dict[str, Any]], config: TrainConfig) -> dict[str, int]:
    """Build token vocabulary from training rows."""
    counts: Counter[str] = Counter()
    for row in rows:
        counts.update(tokenize(row_text(row, include_spec_state=config.include_spec_state)))
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for token, _ in counts.most_common(config.max_vocab_size - len(vocab)):
        vocab[token] = len(vocab)
    return vocab


def encode_row(row: dict[str, Any], vocab: dict[str, int], config: TrainConfig) -> list[int]:
    """Encode one row as token ids."""
    tokens = tokenize(row_text(row, include_spec_state=config.include_spec_state))[: config.max_length]
    if not tokens:
        tokens = [UNK_TOKEN]
    return [vocab.get(token, vocab[UNK_TOKEN]) for token in tokens]


def collate_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """Pad a batch."""
    lengths = torch.stack([item[1] for item in batch])
    max_length = int(lengths.max().item())
    token_ids = torch.zeros((len(batch), max_length), dtype=torch.long)
    labels = torch.stack([item[2] for item in batch])
    row_ids: list[str] = []
    for index, (ids, _, _, row_id) in enumerate(batch):
        token_ids[index, : ids.size(0)] = ids
        row_ids.append(row_id)
    return token_ids, lengths, labels, row_ids


def stratified_split_rows(
    rows: list[dict[str, Any]],
    *,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split rows into stratified train/validation/test partitions."""
    if not math.isclose(train_ratio + validation_ratio + test_ratio, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("train_ratio + validation_ratio + test_ratio must equal 1.0.")
    if min(train_ratio, validation_ratio, test_ratio) <= 0.0:
        raise ValueError("split ratios must all be positive.")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["label"])].append(row)

    rng = random.Random(seed)
    train_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    for label_rows in grouped.values():
        rng.shuffle(label_rows)
        total = len(label_rows)
        train_count = max(1, int(round(total * train_ratio)))
        validation_count = max(1, int(round(total * validation_ratio)))
        if train_count + validation_count >= total:
            overflow = train_count + validation_count - (total - 1)
            if overflow > 0:
                if validation_count > 1:
                    reduction = min(validation_count - 1, overflow)
                    validation_count -= reduction
                    overflow -= reduction
                if overflow > 0 and train_count > 1:
                    reduction = min(train_count - 1, overflow)
                    train_count -= reduction
                    overflow -= reduction
        test_count = total - train_count - validation_count
        if test_count < 1:
            if validation_count > 1:
                validation_count -= 1
                test_count += 1
            elif train_count > 1:
                train_count -= 1
                test_count += 1
        train_rows.extend(label_rows[:train_count])
        validation_rows.extend(label_rows[train_count : train_count + validation_count])
        test_rows.extend(label_rows[train_count + validation_count :])

    rng.shuffle(train_rows)
    rng.shuffle(validation_rows)
    rng.shuffle(test_rows)
    return train_rows, validation_rows, test_rows


def class_weights(rows: list[dict[str, Any]], label_to_id: dict[str, int]) -> torch.Tensor:
    """Return inverse-frequency class weights."""
    counts = Counter(str(row["label"]) for row in rows)
    total = sum(counts.values())
    weights = []
    for label in LABELS:
        count = counts[label]
        weights.append(total / (len(LABELS) * count) if count else 0.0)
    return torch.tensor(weights, dtype=torch.float)


def train_model(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    *,
    vocab: dict[str, int],
    label_to_id: dict[str, int],
    config: TrainConfig,
    device: torch.device,
    pretrained_embeddings: torch.Tensor | None = None,
    freeze_embeddings: bool = False,
    output_dir: Path | None = None,
    checkpoint_every: int = 10,
) -> tuple[BiLSTMIntentModel, list[dict[str, Any]]]:
    """Train model and keep the best validation checkpoint in memory."""
    torch.manual_seed(config.seed)
    model = BiLSTMIntentModel(
        vocab_size=len(vocab),
        num_labels=len(label_to_id),
        embedding_dim=config.embedding_dim,
        hidden_dim=config.hidden_dim,
        lstm_layers=config.lstm_layers,
        dropout=config.dropout,
        pretrained_embeddings=pretrained_embeddings,
        freeze_embeddings=freeze_embeddings,
    ).to(device)
    train_dataset = IntentDataset(train_rows, vocab=vocab, label_to_id=label_to_id, config=config)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_rows, label_to_id).to(device))

    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    best_macro_f1 = -math.inf
    stale_epochs = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0
        for token_ids, lengths, labels, _ in train_loader:
            token_ids = token_ids.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(token_ids, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.item()) * labels.size(0)
            total_examples += labels.size(0)

        val_predictions = predict_rows(model, val_rows, vocab=vocab, config=config, device=device)
        val_metrics = compute_metrics(val_rows, [prediction["label"] for prediction in val_predictions])
        mean_loss = total_loss / max(total_examples, 1)
        epoch_record = {
            "epoch": epoch,
            "train_loss": mean_loss,
            "val_macro_f1": val_metrics["macro_f1"],
            "val_accuracy": val_metrics["accuracy"],
        }
        history.append(epoch_record)
        print(
            f"epoch {epoch}/{config.epochs} "
            f"loss={mean_loss:.4f} val_macro_f1={val_metrics['macro_f1']:.3f} "
            f"val_acc={val_metrics['accuracy']:.3f}",
            flush=True,
        )

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                print(f"early stopping after {epoch} epochs", flush=True)
                break

        if output_dir and epoch % checkpoint_every == 0:
            ckpt_path = output_dir / f"model_epoch_{epoch}.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "config": asdict(config),
                    "labels": LABELS,
                    "vocab_size": len(vocab),
                    "val_macro_f1": val_metrics["macro_f1"],
                },
                ckpt_path,
            )
            print(f"checkpoint saved: {ckpt_path}", flush=True)

    model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict_rows(
    model: BiLSTMIntentModel,
    rows: list[dict[str, Any]],
    *,
    vocab: dict[str, int],
    config: TrainConfig,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Predict labels and probabilities for rows."""
    dataset = IntentDataset(rows, vocab=vocab, label_to_id={label: i for i, label in enumerate(LABELS)}, config=config)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False, collate_fn=collate_batch)
    model.eval()
    predictions: list[dict[str, Any]] = []
    id_to_row = {str(row["id"]): row for row in rows}
    for token_ids, lengths, _, row_ids in loader:
        token_ids = token_ids.to(device)
        lengths = lengths.to(device)
        probabilities = torch.softmax(model(token_ids, lengths), dim=1).cpu()
        for row_id, probs in zip(row_ids, probabilities, strict=True):
            prob_list = [float(value) for value in probs.tolist()]
            top_index = max(range(len(prob_list)), key=prob_list.__getitem__)
            label = LABELS[top_index]
            max_probability = prob_list[top_index]
            confidence = confidence_from_probability(max_probability)
            if config.low_confidence_policy == "force_unclear" and confidence == "low":
                label = "unclear"
            source_row = id_to_row[row_id]
            predictions.append(
                {
                    "id": row_id,
                    "text": source_row["text"],
                    "conversation_window": source_row.get("conversation_window", []),
                    "gold_label": source_row["label"],
                    "label": label,
                    "confidence": confidence,
                    "max_probability": max_probability,
                    "probabilities": dict(zip(LABELS, prob_list, strict=True)),
                }
            )
    return predictions


def confidence_from_probability(probability: float) -> str:
    """Map max probability to the existing confidence labels."""
    if probability >= 0.75:
        return "high"
    if probability >= 0.45:
        return "medium"
    return "low"


def compute_metrics(rows: list[dict[str, Any]], predictions: list[str]) -> dict[str, Any]:
    """Compute accuracy, macro F1, per-label metrics, and operational recalls."""
    counts = {label: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for label in LABELS}
    correct = 0
    confusion = {gold: {predicted: 0 for predicted in LABELS} for gold in LABELS}
    for row, predicted in zip(rows, predictions, strict=True):
        gold = str(row["label"])
        if gold == predicted:
            correct += 1
        confusion[gold][predicted] += 1
        for label in LABELS:
            if gold == label and predicted == label:
                counts[label]["tp"] += 1
            elif gold != label and predicted == label:
                counts[label]["fp"] += 1
            elif gold == label and predicted != label:
                counts[label]["fn"] += 1
            else:
                counts[label]["tn"] += 1

    per_label: dict[str, dict[str, float]] = {}
    f1_values: list[float] = []
    for label, stats in counts.items():
        precision = safe_div(stats["tp"], stats["tp"] + stats["fp"])
        recall = safe_div(stats["tp"], stats["tp"] + stats["fn"])
        f1 = safe_div(2.0 * precision * recall, precision + recall) if precision + recall else 0.0
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": stats["tp"] + stats["fn"],
        }
        f1_values.append(f1)

    return {
        "accuracy": safe_div(correct, len(rows)),
        "macro_f1": safe_div(sum(f1_values), len(f1_values)),
        "per_label": per_label,
        "confusion_matrix": confusion,
        "escalation_recall": grouped_recall(rows, predictions, ESCALATION_LABELS),
        "resolution_recall": grouped_recall(rows, predictions, RESOLUTION_LABELS),
    }


def grouped_recall(rows: list[dict[str, Any]], predictions: list[str], labels: set[str]) -> float:
    """Compute recall for a group of labels."""
    positives = 0
    hits = 0
    for row, predicted in zip(rows, predictions, strict=True):
        gold = str(row["label"])
        if gold in labels:
            positives += 1
            if predicted == gold:
                hits += 1
    return safe_div(hits, positives)


def safe_div(numerator: float, denominator: float) -> float:
    """Divide safely."""
    if denominator == 0:
        return 0.0
    return numerator / denominator


def lexical_predict(row: dict[str, Any]) -> str:
    """Return a simple keyword baseline prediction."""
    text = normalize_text(window_text(row))
    if contains_any(text, ["not my loan", "wrong person", "already paid", "already cleared", "incorrect", "wrong amount", "galat", "mera account nahi", "mera loan nahi", "statement check"]):
        return "disputes"
    if contains_any(text, ["not pay", "refuse", "not giving money", "nahi dunga", "nahi bharna", "payment nahi karni", "paisa nahi milega", "paise nahi dunga"]):
        return "refuses"
    if contains_any(text, ["lost my job", "medical", "hospital", "hospitalized", "no income", "financial crisis", "job chali", "bimari", "business band", "salary nahi", "cannot pay"]):
        return "hardship"
    if contains_any(text, ["next week", "next month", "tomorrow", "salary date", "time", "call me", "kal", "shaam", "ten days", "friday", "thoda time"]):
        return "asks_time"
    if contains_any(text, ["full closure", "complete closure", "foreclosure", "close my loan", "close the account", "pura", "total closure", "account band"]):
        return "wants_closure"
    if contains_any(text, ["settle", "settlement", "discount", "reduced amount", "lower amount", "kam amount", "partial amount", "waive"]):
        return "wants_settlement"
    return "unclear"


def contains_any(text: str, phrases: list[str]) -> bool:
    """Return whether text contains any phrase."""
    return any(phrase in text for phrase in phrases)


def majority_label(rows: list[dict[str, Any]]) -> str:
    """Return most common label."""
    return Counter(str(row["label"]) for row in rows).most_common(1)[0][0]


def latency_summary(model: BiLSTMIntentModel, rows: list[dict[str, Any]], vocab: dict[str, int], config: TrainConfig, device: torch.device) -> dict[str, float]:
    """Measure per-row inference latency."""
    timings: list[float] = []
    for row in rows:
        started = time.perf_counter()
        predict_rows(model, [row], vocab=vocab, config=config, device=device)
        timings.append((time.perf_counter() - started) * 1000.0)
    timings.sort()
    return {
        "p50_ms": percentile(timings, 0.50),
        "p95_ms": percentile(timings, 0.95),
    }


def percentile(values: list[float], q: float) -> float:
    """Return nearest-rank percentile."""
    if not values:
        return 0.0
    index = min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))
    return values[index]


def write_json(path: Path, payload: Any) -> None:
    """Write JSON with stable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write JSONL rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> int:
    """Train and evaluate the BiLSTM experiment."""
    _defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=_defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=_defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=_defaults.learning_rate)
    parser.add_argument("--embedding-dim", type=int, default=_defaults.embedding_dim)
    parser.add_argument("--hidden-dim", type=int, default=_defaults.hidden_dim)
    parser.add_argument("--dropout", type=float, default=_defaults.dropout)
    parser.add_argument("--patience", type=int, default=_defaults.patience)
    parser.add_argument("--seed", type=int, default=_defaults.seed)
    parser.add_argument("--no-spec-state", action="store_true")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--low-confidence-policy", choices=["keep_top_label", "force_unclear"], default="keep_top_label")
    parser.add_argument(
        "--fasttext-model", type=Path, default=None,
        help="Path to a FastText .bin model for pretrained embeddings (overrides --embedding-dim to match the model dimension, typically 300).",
    )
    parser.add_argument(
        "--freeze-embeddings", action="store_true",
        help="Freeze the pretrained embedding layer during training (only applies when --fasttext-model is set).",
    )
    args = parser.parse_args()

    pretrained_embeddings: torch.Tensor | None = None
    freeze_embeddings: bool = args.freeze_embeddings
    effective_embedding_dim: int = args.embedding_dim

    config = TrainConfig(
        embedding_dim=effective_embedding_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
        include_spec_state=not args.no_spec_state,
        low_confidence_policy=args.low_confidence_policy,
    )
    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = load_rows(args.input)
    train_rows, val_rows, test_rows = stratified_split_rows(
        rows,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
        seed=config.seed,
    )
    label_to_id = {label: index for index, label in enumerate(LABELS)}
    vocab = build_vocab(train_rows, config)

    if args.fasttext_model:
        pretrained_embeddings, ft_dim = load_fasttext_embeddings(
            str(args.fasttext_model), vocab,
        )
        effective_embedding_dim = ft_dim
        config = TrainConfig(
            embedding_dim=ft_dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            epochs=args.epochs,
            patience=args.patience,
            seed=args.seed,
            include_spec_state=not args.no_spec_state,
            low_confidence_policy=args.low_confidence_policy,
        )

    print(
        f"loaded rows train={len(train_rows)} val={len(val_rows)} test={len(test_rows)} "
        f"vocab={len(vocab)} embedding_dim={config.embedding_dim} device={device}",
        flush=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model, history = train_model(
        train_rows,
        val_rows,
        vocab=vocab,
        label_to_id=label_to_id,
        config=config,
        device=device,
        pretrained_embeddings=pretrained_embeddings,
        freeze_embeddings=freeze_embeddings,
        output_dir=args.output_dir,
    )
    test_predictions = predict_rows(model, test_rows, vocab=vocab, config=config, device=device)
    test_metrics = compute_metrics(test_rows, [prediction["label"] for prediction in test_predictions])
    val_predictions = predict_rows(model, val_rows, vocab=vocab, config=config, device=device)
    val_metrics = compute_metrics(val_rows, [prediction["label"] for prediction in val_predictions])

    lexical_predictions = [lexical_predict(row) for row in test_rows]
    majority = majority_label(train_rows)
    majority_predictions = [majority for _ in test_rows]
    latency = latency_summary(model, test_rows, vocab, config, device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
            "labels": LABELS,
            "vocab_size": len(vocab),
            "fasttext_model": str(args.fasttext_model) if args.fasttext_model else None,
            "freeze_embeddings": freeze_embeddings,
        },
        args.output_dir / "model.pt",
    )
    tokenizer_meta: dict[str, Any] = {"type": "regex_word", "vocab": vocab}
    if args.fasttext_model:
        tokenizer_meta["pretrained_embeddings"] = {
            "source": "fasttext",
            "model": str(args.fasttext_model),
            "dimension": config.embedding_dim,
            "frozen": freeze_embeddings,
        }
    write_json(args.output_dir / "tokenizer.json", tokenizer_meta)
    write_json(args.output_dir / "label_map.json", {"label_to_id": label_to_id, "id_to_label": LABELS})
    write_json(args.output_dir / "config.json", asdict(config))
    embedding_info: dict[str, Any] = {"type": "random", "dim": config.embedding_dim}
    if args.fasttext_model:
        embedding_info = {
            "type": "fasttext",
            "model": str(args.fasttext_model),
            "dim": config.embedding_dim,
            "frozen": freeze_embeddings,
        }
    write_json(
        args.output_dir / "bilstm_intent_metrics.json",
        {
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "test_rows": len(test_rows),
            "embeddings": embedding_info,
            "validation": val_metrics,
            "test": test_metrics,
            "baselines": {
                "lexical": compute_metrics(test_rows, lexical_predictions),
                "majority": compute_metrics(test_rows, majority_predictions),
            },
            "latency": latency,
            "history": history,
        },
    )
    write_json(args.output_dir / "bilstm_intent_confusion_matrix.json", test_metrics["confusion_matrix"])

    error_rows = [
        prediction
        for prediction in test_predictions
        if prediction["gold_label"] != prediction["label"]
    ]
    write_jsonl(args.output_dir / "bilstm_intent_errors.jsonl", error_rows)
    write_jsonl(args.output_dir / "bilstm_intent_predictions.jsonl", test_predictions)

    print(
        "test "
        f"macro_f1={test_metrics['macro_f1']:.3f} "
        f"accuracy={test_metrics['accuracy']:.3f} "
        f"escalation_recall={test_metrics['escalation_recall']:.3f} "
        f"p95_ms={latency['p95_ms']:.2f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
