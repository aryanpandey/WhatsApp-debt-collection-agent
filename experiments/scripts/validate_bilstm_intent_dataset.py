"""Validate the BiLSTM borrower-intent JSONL dataset."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_INPUT = Path("experiments/datasets/borrower_intent_bilstm_seed.jsonl")
ALLOWED_LABELS = {
    "unclear",
    "clear_response",
    "wants_settlement",
    "wants_closure",
    "refuses",
    "disputes",
    "hardship",
    "asks_time",
}
ALLOWED_SPLITS = {"train", "val", "test"}
REQUIRED_FIELDS = {"id", "split", "text", "user_messages", "spec_state", "label"}


def load_rows(path: Path) -> list[dict[str, Any]]:
    """Load JSONL rows."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            row["_line_number"] = line_number
            rows.append(row)
    return rows


def validate_rows(rows: list[dict[str, Any]]) -> list[str]:
    """Return dataset validation errors."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    split_label_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for row in rows:
        line = row.get("_line_number", "?")
        missing = REQUIRED_FIELDS - set(row)
        if missing:
            errors.append(f"line {line}: missing required fields: {', '.join(sorted(missing))}")
            continue

        row_id = str(row["id"])
        if row_id in seen_ids:
            errors.append(f"line {line}: duplicate id: {row_id}")
        seen_ids.add(row_id)

        if not str(row["text"]).strip():
            errors.append(f"line {line}: text is empty")
        messages = row.get("user_messages")
        if not isinstance(messages, list):
            errors.append(f"line {line}: user_messages must be a list")
        else:
            clean_messages = [str(message).strip() for message in messages]
            if not 1 <= len(clean_messages) <= 3:
                errors.append(f"line {line}: user_messages must contain 1 to 3 messages")
            if any(not message for message in clean_messages):
                errors.append(f"line {line}: user_messages contains an empty message")
            if clean_messages and str(row["text"]).strip() != clean_messages[-1]:
                errors.append(f"line {line}: text must match the latest user_messages entry")
        split = str(row["split"])
        label = str(row["label"])
        if split not in ALLOWED_SPLITS:
            errors.append(f"line {line}: invalid split: {split}")
        if label not in ALLOWED_LABELS:
            errors.append(f"line {line}: invalid label: {label}")
        if split in ALLOWED_SPLITS and label in ALLOWED_LABELS:
            split_label_counts[split][label] += 1

    for split in sorted(ALLOWED_SPLITS):
        for label in sorted(ALLOWED_LABELS):
            if split_label_counts[split][label] == 0:
                errors.append(f"split {split}: missing label {label}")

    return errors


def main() -> int:
    """Validate dataset file and print label coverage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args()

    rows = load_rows(args.input)
    errors = validate_rows(rows)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1

    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        counts[str(row["split"])][str(row["label"])] += 1

    print(f"valid rows: {len(rows)}")
    for split in sorted(ALLOWED_SPLITS):
        total = sum(counts[split].values())
        print(f"{split}: {total}")
        for label in sorted(ALLOWED_LABELS):
            print(f"  {label}: {counts[split][label]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
