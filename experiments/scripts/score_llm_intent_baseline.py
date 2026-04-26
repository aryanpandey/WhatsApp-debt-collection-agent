"""Score the existing LLM classifier on the BiLSTM borrower-intent dataset."""

from __future__ import annotations

import argparse
import json
import math
import random
from datetime import UTC, datetime
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.domain.models import BorrowerMessage, ConversationContext
from src.nlp.classification_engine import ClassificationEngine


DEFAULT_INPUT = Path("experiments/datasets/borrower_intent_bilstm_seed.jsonl")
DEFAULT_OUTPUT = Path("experiments/outputs/bilstm_intent/llm_baseline_predictions.jsonl")
DEFAULT_METRICS = Path("experiments/outputs/bilstm_intent/llm_baseline_metrics.json")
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


def load_rows(path: Path) -> list[dict[str, Any]]:
    """Load dataset rows."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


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


def score_rows(rows: list[dict[str, Any]], classifier: ClassificationEngine) -> list[dict[str, Any]]:
    """Run the production LLM classifier over rows."""
    predictions: list[dict[str, Any]] = []
    for row in rows:
        combined_text = window_text(row)
        message = BorrowerMessage(
            conversation_id=f"intent-baseline-{row['id']}",
            borrower_id="borrower-intent-baseline",
            text=combined_text,
            received_at=datetime(2026, 4, 24, tzinfo=UTC),
            channel="experiment",
        )
        context = ConversationContext(
            conversation_id=message.conversation_id,
            borrower_id=message.borrower_id,
            spec_state=str(row["spec_state"]),
            execution_state="classification_pending",
            micro_state=None,
            pos=None,
            tos=None,
            settlement_floor=None,
            metadata={},
        )
        result = classifier.classify(message, context)
        predictions.append(
            {
                "id": row["id"],
                "text": row["text"],
                "conversation_window": row.get("conversation_window", []),
                "spec_state": row["spec_state"],
                "gold_label": row["label"],
                "predicted_label": result.label,
                "confidence": result.confidence,
                "rationale": result.rationale,
            }
        )
    return predictions


def window_text(row: dict[str, Any]) -> str:
    """Return the sliding window text passed to the LLM baseline.

    Supports the ``conversation_window`` format (interleaved agent/borrower)
    and the legacy ``user_messages`` format (borrower-only).
    """
    conv_window = row.get("conversation_window")
    if isinstance(conv_window, list) and conv_window:
        parts: list[str] = []
        for msg in conv_window[-6:]:
            role = msg.get("role", "borrower")
            label = "Agent" if role in ("agent", "bot") else "Borrower"
            text = str(msg.get("text", "")).strip()
            if text:
                parts.append(f"{label}: {text}")
        if parts:
            return "\n".join(parts)

    messages = row.get("user_messages")
    if isinstance(messages, list):
        window = [str(m).strip() for m in messages[-3:] if str(m).strip()]
        if window:
            return "\n".join(f"Borrower message {i + 1}: {m}" for i, m in enumerate(window))

    return str(row["text"])


def compute_metrics(rows: list[dict[str, Any]], predictions: list[str]) -> dict[str, Any]:
    """Compute classification metrics."""
    counts = {label: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for label in LABELS}
    confusion = {gold: {predicted: 0 for predicted in LABELS} for gold in LABELS}
    correct = 0
    for row, predicted in zip(rows, predictions, strict=True):
        gold = str(row["label"])
        if gold == predicted:
            correct += 1
        if predicted not in LABELS:
            predicted = "unclear"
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
    """Compute grouped recall."""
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


def write_json(path: Path, payload: Any) -> None:
    """Write JSON payload."""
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
    """Run the LLM baseline scorer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--metrics-output", type=Path, default=DEFAULT_METRICS)
    args = parser.parse_args()

    rows = load_rows(args.input)
    _, _, rows = stratified_split_rows(
        rows,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    predictions = score_rows(rows, ClassificationEngine())
    metrics = compute_metrics(rows, [str(row["predicted_label"]) for row in predictions])
    write_jsonl(args.output, predictions)
    write_json(args.metrics_output, metrics)
    print(
        f"llm baseline test_rows={len(rows)} "
        f"macro_f1={metrics['macro_f1']:.3f} accuracy={metrics['accuracy']:.3f} "
        f"escalation_recall={metrics['escalation_recall']:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
