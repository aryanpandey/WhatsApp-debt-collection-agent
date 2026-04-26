"""Shared helpers for Qwen2.5 7B fine-tuning experiments."""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


PINNED_OLLAMA_MODEL = "qwen2.5:7b-instruct-q4_0"
PINNED_HF_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_DB_PATH = Path("data/conversation_agent.sqlite3")


@dataclass(frozen=True, slots=True)
class DatasetSplits:
    """Conversation IDs assigned to train/validation/test splits."""

    train: set[str]
    validation: set[str]
    test: set[str]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load a JSONL file into dictionaries."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_experiment_config(path: Path) -> dict[str, Any]:
    """Load an experiment YAML config."""
    try:
        import yaml
    except ImportError:
        return _load_simple_yaml(path)
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """Write JSONL rows and return the number of rows written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def _load_simple_yaml(path: Path) -> dict[str, Any]:
    """Parse the small subset of YAML used by experiment configs."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any] | list[Any]]] = [(-1, root)]
    pending_list_key: tuple[int, dict[str, Any], str] | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        line = raw_line.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if line.startswith("- "):
            if not isinstance(parent, list):
                if pending_list_key is None:
                    raise ValueError(f"Invalid YAML list item: {line}")
                list_parent = pending_list_key[1]
                key = pending_list_key[2]
                list_parent[key] = []
                parent = list_parent[key]
                stack.append((pending_list_key[0], parent))
            parent.append(_coerce_scalar(line[2:]))  # type: ignore[union-attr]
            continue
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip()
        if not isinstance(parent, dict):
            raise ValueError(f"Invalid YAML mapping under list: {line}")
        if value:
            parent[key] = _coerce_scalar(value)
            pending_list_key = None
        else:
            parent[key] = {}
            pending_list_key = (indent + 2, parent, key)
            stack.append((indent, parent[key]))
    return root


def _coerce_scalar(value: str) -> Any:
    """Coerce basic YAML scalar strings."""
    if value in {"true", "True"}:
        return True
    if value in {"false", "False"}:
        return False
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value.strip("\"'")


def deterministic_split(
    conversation_ids: Iterable[str],
    *,
    seed: int,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
) -> DatasetSplits:
    """Create deterministic conversation-level splits."""
    ids = sorted(set(conversation_ids))
    rng = random.Random(seed)
    rng.shuffle(ids)
    train_cut = int(round(len(ids) * train_ratio))
    validation_cut = train_cut + int(round(len(ids) * validation_ratio))
    return DatasetSplits(
        train=set(ids[:train_cut]),
        validation=set(ids[train_cut:validation_cut]),
        test=set(ids[validation_cut:]),
    )


def split_name(conversation_id: str, splits: DatasetSplits) -> str:
    """Return the split name for a conversation ID."""
    if conversation_id in splits.train:
        return "train"
    if conversation_id in splits.validation:
        return "validation"
    if conversation_id in splits.test:
        return "test"
    raise KeyError(f"conversation_id not present in splits: {conversation_id}")


def load_annotations(annotations_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Load annotations grouped by conversation ID."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(annotations_dir.glob("*.jsonl")):
        for row in load_jsonl(path):
            grouped[str(row["conversation_id"])].append(row)
    return grouped


def consensus_annotation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Collapse one or more annotations into a stable training label."""
    if not rows:
        return {
            "quality_score": 0.5,
            "risk_flags": [],
            "failure_points": [],
            "overall_assessment": "No annotation available.",
            "annotation_count": 0,
        }

    annotation_count = len(rows)
    quality_score = sum(float(row.get("quality_score", 0.5)) for row in rows) / annotation_count
    min_votes = 2 if annotation_count >= 3 else 1
    risk_counter = Counter(flag for row in rows for flag in row.get("risk_flags", []))
    category_counter = Counter(
        failure.get("category")
        for row in rows
        for failure in row.get("failure_points", [])
        if failure.get("category")
    )
    failure_points: list[dict[str, Any]] = []
    for category, votes in category_counter.items():
        if votes < min_votes:
            continue
        matching = [
            failure
            for row in rows
            for failure in row.get("failure_points", [])
            if failure.get("category") == category
        ]
        first = matching[0]
        severity = sum(float(item.get("severity", 0.5)) for item in matching) / len(matching)
        failure_points.append(
            {
                "turn": int(first.get("turn", 0)),
                "category": str(category),
                "severity": round(severity, 3),
                "note": str(first.get("note", "")),
            }
        )

    return {
        "quality_score": round(quality_score, 3),
        "risk_flags": sorted(flag for flag, votes in risk_counter.items() if votes >= min_votes),
        "failure_points": sorted(failure_points, key=lambda item: (item["turn"], item["category"])),
        "overall_assessment": str(rows[0].get("overall_assessment", "")),
        "annotation_count": annotation_count,
    }


def load_outcomes(path: Path) -> dict[str, dict[str, Any]]:
    """Load outcomes keyed by conversation ID."""
    return {str(row["conversation_id"]): row for row in load_jsonl(path)}


def render_conversation(conversation: dict[str, Any], *, max_messages: int | None = None) -> str:
    """Render a production log conversation for prompt input."""
    messages = conversation.get("messages", [])
    if max_messages is not None:
        messages = messages[:max_messages]
    lines: list[str] = []
    for message in messages:
        role = str(message.get("role", "unknown")).title()
        turn = message.get("turn", "?")
        text = str(message.get("text", "")).strip()
        lines.append(f"{turn}. {role}: {text}")
    return "\n".join(lines)


def borrower_messages(conversation: dict[str, Any]) -> list[dict[str, Any]]:
    """Return borrower messages from a production log."""
    return [message for message in conversation.get("messages", []) if message.get("role") == "borrower"]


def bot_messages(conversation: dict[str, Any]) -> list[dict[str, Any]]:
    """Return bot messages from a production log."""
    return [message for message in conversation.get("messages", []) if message.get("role") == "bot"]


def stable_id(*parts: Any) -> str:
    """Return a deterministic short ID for a generated dataset row."""
    raw = "|".join(str(part) for part in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def validate_pinned_registry(db_path: Path = DEFAULT_DB_PATH) -> list[str]:
    """Return warnings if the local model registry differs from the pinned experiment base."""
    if not db_path.exists():
        return [f"model registry not found at {db_path}; using pinned base {PINNED_OLLAMA_MODEL}"]

    rows = sqlite3.connect(db_path).execute("SELECT component, version FROM model_registry").fetchall()
    warnings: list[str] = []
    llm_components = {
        "pipeline_llm",
        "judge_llm",
        "classification_model",
        "micro_state_model",
        "response_model",
    }
    for component, version in rows:
        if component in llm_components and version != PINNED_OLLAMA_MODEL:
            warnings.append(
                f"registry drift: {component}={version}; experiment pins {PINNED_OLLAMA_MODEL}"
            )
    return warnings


def chat_row(
    *,
    row_id: str,
    task: str,
    source: str,
    conversation_id: str,
    split: str,
    system: str,
    user: str,
    assistant: dict[str, Any] | str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a chat-style SFT row."""
    content = assistant if isinstance(assistant, str) else json.dumps(assistant, ensure_ascii=False, sort_keys=True)
    return {
        "id": row_id,
        "task": task,
        "source": source,
        "conversation_id": conversation_id,
        "split": split,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": content},
        ],
        "metadata": metadata or {},
    }


def write_split_files(
    rows: list[dict[str, Any]],
    *,
    train_path: Path,
    validation_path: Path,
    test_path: Path,
) -> dict[str, int]:
    """Write rows to train/validation/test JSONL files."""
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for row in rows:
        by_split[str(row["split"])].append(row)
    return {
        "train": write_jsonl(train_path, by_split["train"]),
        "validation": write_jsonl(validation_path, by_split["validation"]),
        "test": write_jsonl(test_path, by_split["test"]),
    }
