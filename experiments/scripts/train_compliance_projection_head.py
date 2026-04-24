"""Train and evaluate a contrastive projection head for compliance embeddings."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any
from datetime import datetime, timezone

from projection_head import ProjectionHead, ProjectionHeadConfig


DEFAULT_INPUT = Path("experiments/datasets/compliance_projection_head_dataset.jsonl")
DEFAULT_OUTPUT_MODEL = Path("experiments/outputs/compliance_projection_head.json")
DEFAULT_OUTPUT_METRICS = Path("experiments/outputs/compliance_projection_head_metrics.json")


def log(message: str) -> None:
    """Print a timestamped experiment log line."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{timestamp}] {message}", flush=True)


def load_rows(path: Path) -> list[dict[str, Any]]:
    """Load JSONL rows from disk."""
    log(f"loading dataset: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    log(f"loaded {len(rows)} rows from dataset")
    return rows


def split_stratified(
    rows: list[dict[str, Any]],
    *,
    validation_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split rows into train and validation partitions while preserving label balance."""
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be between 0 and 1.")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        label = str(row["label"])
        grouped[label].append(row)

    rng = random.Random(seed)
    train_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    for label_rows in grouped.values():
        rng.shuffle(label_rows)
        cut = max(1, int(round(len(label_rows) * (1.0 - validation_ratio))))
        cut = min(cut, len(label_rows) - 1) if len(label_rows) > 1 else len(label_rows)
        train_rows.extend(label_rows[:cut])
        validation_rows.extend(label_rows[cut:])

    rng.shuffle(train_rows)
    rng.shuffle(validation_rows)
    return train_rows, validation_rows


def compute_metrics(rows: list[dict[str, Any]], predictions: list[str]) -> dict[str, Any]:
    """Compute macro and per-label metrics."""
    labels = sorted({str(row["label"]) for row in rows} | set(predictions))
    counts = {
        label: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
        }
        for label in labels
    }

    correct = 0
    for row, predicted in zip(rows, predictions, strict=True):
        actual = str(row["label"])
        if actual == predicted:
            correct += 1
        for label in labels:
            if actual == label and predicted == label:
                counts[label]["tp"] += 1
            elif actual != label and predicted == label:
                counts[label]["fp"] += 1
            elif actual == label and predicted != label:
                counts[label]["fn"] += 1
            else:
                counts[label]["tn"] += 1

    per_label: dict[str, dict[str, float]] = {}
    f1_values: list[float] = []
    for label, stats in counts.items():
        precision = _safe_div(stats["tp"], stats["tp"] + stats["fp"])
        recall = _safe_div(stats["tp"], stats["tp"] + stats["fn"])
        f1 = _safe_div(2.0 * precision * recall, precision + recall) if precision + recall else 0.0
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": stats["tp"] + stats["fn"],
        }
        f1_values.append(f1)

    none_stats = counts.get("none", {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
    return {
        "accuracy": _safe_div(correct, len(rows)),
        "macro_f1": _safe_div(sum(f1_values), len(f1_values)),
        "per_label": per_label,
        "none_false_positive_rate": _safe_div(none_stats["fp"], none_stats["fp"] + none_stats["tn"]),
    }


def _safe_div(numerator: float, denominator: float) -> float:
    """Return a safe division result."""
    if denominator == 0:
        return 0.0
    return numerator / denominator


def compute_cross_entropy_loss(
    examples: list[tuple[str, str]],
    head: ProjectionHead,
) -> float:
    """Compute mean negative log-likelihood over labeled examples."""
    if not examples:
        return 0.0

    losses: list[float] = []
    for label, text in examples:
        assessment = head.assess(text)
        probability = assessment.scores.get(label, 0.0)
        losses.append(-math.log(max(probability, 1e-12)))
    return sum(losses) / len(losses)


def main() -> int:
    """Train the projection head and write the learned artifact to disk."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="JSONL file with text/label rows.")
    parser.add_argument(
        "--output-model",
        type=Path,
        default=DEFAULT_OUTPUT_MODEL,
        help="Where to write the learned artifact.",
    )
    parser.add_argument(
        "--output-metrics",
        type=Path,
        default=DEFAULT_OUTPUT_METRICS,
        help="JSON file for train/validation metrics.",
    )
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--input-dim", type=int, default=2048)
    parser.add_argument("--projected-dim", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    rows = load_rows(args.input)
    if not rows:
        raise ValueError("input dataset is empty.")
    labels = {str(row["label"]) for row in rows}
    if "none" not in labels:
        raise ValueError("dataset must include a 'none' label.")
    log(f"labels discovered: {', '.join(sorted(labels))}")

    train_rows, validation_rows = split_stratified(rows, validation_ratio=args.validation_ratio, seed=args.seed)
    train_examples = [(str(row["label"]), str(row["text"])) for row in train_rows]
    validation_examples = [(str(row["label"]), str(row["text"])) for row in validation_rows]
    log(f"train split: {len(train_examples)} examples")
    log(f"validation split: {len(validation_examples)} examples")

    config = ProjectionHeadConfig(
        input_dim=args.input_dim,
        projected_dim=args.projected_dim,
        learning_rate=args.learning_rate,
        temperature=args.temperature,
        epochs=args.epochs,
        margin=args.margin,
        seed=args.seed,
    )
    log(
        "initializing projection head "
        f"(input_dim={config.input_dim}, projected_dim={config.projected_dim}, epochs={config.epochs})"
    )
    head = ProjectionHead.train(train_examples, config=config, log_fn=log)
    log(f"saving learned artifact to {args.output_model}")
    head.save(args.output_model)
    log("saved projection head artifact")

    train_loss = compute_cross_entropy_loss(train_examples, head)
    validation_loss = compute_cross_entropy_loss(validation_examples, head)
    log(f"train loss: {train_loss:.6f}")
    log(f"validation loss: {validation_loss:.6f}")

    validation_predictions = [head.assess(text).dominant_label for _, text in validation_examples]
    metrics = {
        "config": asdict(config),
        "train_size": len(train_examples),
        "validation_size": len(validation_examples),
        "train_loss": train_loss,
        "validation_loss": validation_loss,
        "validation": compute_metrics(validation_rows, validation_predictions),
    }
    args.output_metrics.parent.mkdir(parents=True, exist_ok=True)
    with args.output_metrics.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
    log(f"saved metrics to {args.output_metrics}")

    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
