"""Score the existing LLM classifier on the BiLSTM borrower-intent dataset."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.domain.models import BorrowerMessage, ConversationContext
from src.nlp.classification_engine import ClassificationEngine


DEFAULT_INPUT = Path("experiments/datasets/borrower_intent_bilstm_seed.jsonl")
DEFAULT_OUTPUT = Path("experiments/outputs/bilstm_intent/llm_baseline_predictions.jsonl")
DEFAULT_METRICS = Path("experiments/outputs/bilstm_intent/llm_baseline_metrics.json")
LABELS = [
    "unclear",
    "wants_settlement",
    "wants_closure",
    "refuses",
    "disputes",
    "hardship",
    "asks_time",
]
ESCALATION_LABELS = {"refuses", "disputes", "hardship"}
RESOLUTION_LABELS = {"wants_settlement", "wants_closure"}


def load_rows(path: Path, split: str) -> list[dict[str, Any]]:
    """Load dataset rows for one split."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row["split"]) == split:
                rows.append(row)
    return rows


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
                "user_messages": row.get("user_messages", [row["text"]]),
                "spec_state": row["spec_state"],
                "gold_label": row["label"],
                "predicted_label": result.label,
                "confidence": result.confidence,
                "rationale": result.rationale,
            }
        )
    return predictions


def window_text(row: dict[str, Any]) -> str:
    """Return the sliding window text passed to the LLM baseline."""
    messages = row.get("user_messages")
    if not isinstance(messages, list):
        return str(row["text"])
    window = [str(message).strip() for message in messages[-3:] if str(message).strip()]
    if not window:
        return str(row["text"])
    return "\n".join(f"Borrower message {index + 1}: {message}" for index, message in enumerate(window))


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
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--metrics-output", type=Path, default=DEFAULT_METRICS)
    args = parser.parse_args()

    rows = load_rows(args.input, args.split)
    predictions = score_rows(rows, ClassificationEngine())
    metrics = compute_metrics(rows, [str(row["predicted_label"]) for row in predictions])
    write_jsonl(args.output, predictions)
    write_json(args.metrics_output, metrics)
    print(
        f"llm baseline split={args.split} rows={len(rows)} "
        f"macro_f1={metrics['macro_f1']:.3f} accuracy={metrics['accuracy']:.3f} "
        f"escalation_recall={metrics['escalation_recall']:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
