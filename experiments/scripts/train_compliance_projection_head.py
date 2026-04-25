"""Train and evaluate a contrastive projection head for compliance embeddings."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from datetime import datetime, timezone
from typing import Any

from projection_head import (
    ProjectionHead,
    ProjectionHeadArtifact,
    ProjectionHeadConfig,
    RepresentationMetrics,
    compute_representation_metrics,
)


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
    *,
    num_threads: int = 1,
) -> float:
    """Compute mean negative log-likelihood over labeled examples."""
    if not examples:
        return 0.0

    if num_threads <= 1:
        losses = [_cross_entropy_loss_for_example(example, head) for example in examples]
    else:
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            losses = list(executor.map(_cross_entropy_loss_for_example_with_head(head), examples))
    return sum(losses) / len(losses)


def format_representation_metrics(metrics: RepresentationMetrics) -> str:
    """Format representation metrics for concise progress logs."""
    return (
        f"centroid_acc={metrics.centroid_accuracy:.3f} "
        f"gap={metrics.separation_gap:.3f} "
        f"nn_acc={metrics.nearest_neighbor_accuracy:.3f} "
        f"triplet_violation={metrics.triplet_violation_rate:.3f}"
    )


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
    parser.add_argument(
        "--num-threads",
        type=int,
        default=8,
        help="Number of worker threads to use for independent evaluation work.",
    )
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    if args.num_threads < 1:
        raise ValueError("num_threads must be at least 1.")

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
    epoch_metrics_history: list[dict[str, Any]] = []

    def on_epoch_complete(epoch_index: int, artifact: ProjectionHeadArtifact) -> None:
        """Compute and log representation metrics after each epoch."""
        train_representation = compute_representation_metrics(
            train_examples,
            artifact=artifact,
            reference_examples=train_examples,
            num_threads=args.num_threads,
        )
        validation_representation = compute_representation_metrics(
            validation_examples,
            artifact=artifact,
            reference_examples=train_examples,
            num_threads=args.num_threads,
        )
        epoch_metrics_history.append(
            {
                "epoch": epoch_index,
                "train": asdict(train_representation),
                "validation": asdict(validation_representation),
            }
        )
        log(
            f"epoch {epoch_index}/{config.epochs}: "
            f"train[{format_representation_metrics(train_representation)}] "
            f"validation[{format_representation_metrics(validation_representation)}]"
        )

    head = ProjectionHead.train(
        train_examples,
        config=config,
        log_fn=log,
        epoch_callback=on_epoch_complete,
    )
    log(f"saving learned artifact to {args.output_model}")
    head.save(args.output_model)
    log("saved projection head artifact")

    train_loss = compute_cross_entropy_loss(train_examples, head, num_threads=args.num_threads)
    validation_loss = compute_cross_entropy_loss(validation_examples, head, num_threads=args.num_threads)
    log(f"train loss: {train_loss:.6f}")
    log(f"validation loss: {validation_loss:.6f}")

    validation_predictions = [head.assess(text).dominant_label for _, text in validation_examples]
    metrics = {
        "config": asdict(config),
        "num_threads": args.num_threads,
        "train_size": len(train_examples),
        "validation_size": len(validation_examples),
        "train_loss": train_loss,
        "validation_loss": validation_loss,
        "epoch_metrics": epoch_metrics_history,
        "validation": compute_metrics(validation_rows, validation_predictions),
    }
    args.output_metrics.parent.mkdir(parents=True, exist_ok=True)
    with args.output_metrics.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
    log(f"saved metrics to {args.output_metrics}")

    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


def _cross_entropy_loss_for_example(example: tuple[str, str], head: ProjectionHead) -> float:
    """Compute the labeled negative log-likelihood for one example."""
    label, text = example
    assessment = head.assess(text)
    probability = assessment.scores.get(label, 0.0)
    return -math.log(max(probability, 1e-12))


def _cross_entropy_loss_for_example_with_head(head: ProjectionHead):
    """Bind the projection head for threaded loss evaluation."""
    def _evaluate(example: tuple[str, str]) -> float:
        return _cross_entropy_loss_for_example(example, head)

    return _evaluate


if __name__ == "__main__":
    raise SystemExit(main())
