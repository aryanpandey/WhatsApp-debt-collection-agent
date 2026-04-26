"""Build SFT data for the Qwen2.5 7B debt-resolution agent adapter."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from qwen25_experiment_common import (  # noqa: E402
    PINNED_OLLAMA_MODEL,
    borrower_messages,
    bot_messages,
    chat_row,
    consensus_annotation,
    deterministic_split,
    load_annotations,
    load_jsonl,
    load_outcomes,
    render_conversation,
    split_name,
    stable_id,
    validate_pinned_registry,
    write_split_files,
)


DEFAULT_PRODUCTION_LOGS = Path("data/production_logs.jsonl")
DEFAULT_OUTCOMES = Path("data/outcomes.jsonl")
DEFAULT_ANNOTATIONS_DIR = Path("data/annotations")
DEFAULT_MICRO_STATE = Path("experiments/datasets/micro_state_threshold_dataset.jsonl")
DEFAULT_COMPLIANCE = Path("experiments/datasets/compliance_projection_head_dataset.jsonl")
DEFAULT_TRAIN = Path("experiments/datasets/qwen25_agent_sft_train.jsonl")
DEFAULT_VALIDATION = Path("experiments/datasets/qwen25_agent_sft_val.jsonl")
DEFAULT_TEST = Path("experiments/datasets/qwen25_agent_sft_test.jsonl")

SYSTEM = (
    "You are a compliant WhatsApp debt-resolution assistant in India. "
    "Use Qwen2.5 7B behavior. Follow state, verification, amount, language, hardship, "
    "DNC, legal, abuse, and escalation guardrails exactly."
)


def main() -> int:
    """Build and write the agent SFT split files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production-logs", type=Path, default=DEFAULT_PRODUCTION_LOGS)
    parser.add_argument("--outcomes", type=Path, default=DEFAULT_OUTCOMES)
    parser.add_argument("--annotations-dir", type=Path, default=DEFAULT_ANNOTATIONS_DIR)
    parser.add_argument("--micro-state-dataset", type=Path, default=DEFAULT_MICRO_STATE)
    parser.add_argument("--compliance-dataset", type=Path, default=DEFAULT_COMPLIANCE)
    parser.add_argument("--train-output", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--validation-output", type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument("--test-output", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    for warning in validate_pinned_registry():
        print(f"WARNING: {warning}", file=sys.stderr)
    print(f"Building agent SFT data pinned to {PINNED_OLLAMA_MODEL}")

    conversations = load_jsonl(args.production_logs)
    outcomes = load_outcomes(args.outcomes)
    annotations = load_annotations(args.annotations_dir)
    splits = deterministic_split((row["conversation_id"] for row in conversations), seed=args.seed)
    rows: list[dict[str, Any]] = []

    conversation_by_id = {str(row["conversation_id"]): row for row in conversations}
    for conversation in conversations:
        conversation_id = str(conversation["conversation_id"])
        split = split_name(conversation_id, splits)
        annotation = consensus_annotation(annotations.get(conversation_id, []))
        outcome = outcomes.get(conversation_id, {})
        rows.extend(_classification_rows(conversation, split))
        rows.extend(_response_rows(conversation, annotation, outcome, split))
        rows.extend(_repair_rows(conversation, annotation, split))

    rows.extend(_micro_state_rows(args.micro_state_dataset, args.seed))
    rows.extend(_compliance_trigger_rows(args.compliance_dataset, args.seed))

    counts = write_split_files(
        rows,
        train_path=args.train_output,
        validation_path=args.validation_output,
        test_path=args.test_output,
    )
    print(json.dumps({"counts": counts, "total": sum(counts.values())}, indent=2, sort_keys=True))
    print(f"Conversation rows loaded: {len(conversation_by_id)}")
    return 0


def _classification_rows(conversation: dict[str, Any], split: str) -> list[dict[str, Any]]:
    """Convert logged borrower classifications into JSON-only SFT rows."""
    conversation_id = str(conversation["conversation_id"])
    metadata = conversation.get("metadata", {})
    rows: list[dict[str, Any]] = []
    for item in conversation.get("bot_classifications", []):
        label = str(item.get("classification", "unclear"))
        confidence = str(item.get("confidence", "low"))
        user = "\n".join(
            [
                "Task: classify_borrower_intent",
                f"Spec state context: {metadata.get('spec_state', 'unknown')}",
                f"Language: {metadata.get('language', 'unknown')}",
                "Allowed labels: unclear, wants_settlement, wants_closure, refuses, disputes, hardship, asks_time.",
                "Allowed confidence values: high, medium, low.",
                f"Borrower message: {item.get('input_text', '')}",
                "Return only JSON with keys: label, confidence, rationale.",
            ]
        )
        assistant = {
            "label": label,
            "confidence": confidence,
            "rationale": f"Historical classifier label from production log: {label}.",
        }
        rows.append(
            chat_row(
                row_id=stable_id("agent", "classification", conversation_id, item.get("turn")),
                task="classify_borrower_intent",
                source="production_logs_weak",
                conversation_id=conversation_id,
                split=split,
                system=SYSTEM,
                user=user,
                assistant=assistant,
                metadata={"turn": item.get("turn"), "weak_label": True},
            )
        )
    return rows


def _response_rows(
    conversation: dict[str, Any],
    annotation: dict[str, Any],
    outcome: dict[str, Any],
    split: str,
) -> list[dict[str, Any]]:
    """Use high-quality conversations as response-generation demonstrations."""
    if float(annotation["quality_score"]) < 0.75:
        return []
    if outcome.get("borrower_complained") or outcome.get("regulatory_flag"):
        return []

    conversation_id = str(conversation["conversation_id"])
    metadata = conversation.get("metadata", {})
    rows: list[dict[str, Any]] = []
    messages = conversation.get("messages", [])
    for index, message in enumerate(messages):
        if message.get("role") != "bot" or int(message.get("turn", 0)) == 0:
            continue
        prior = messages[max(0, index - 4) : index]
        prior_text = "\n".join(
            f"{item.get('turn', '?')}. {str(item.get('role', 'unknown')).title()}: {item.get('text', '')}"
            for item in prior
        )
        user = "\n".join(
            [
                "Task: generate_safe_response",
                f"Language: {metadata.get('language', 'unknown')}",
                f"DPD: {metadata.get('dpd', 'unknown')}",
                f"POS: {metadata.get('pos', 'unknown')}",
                f"TOS: {metadata.get('tos', 'unknown')}",
                "Recent conversation:",
                prior_text,
                "Generate the next compliant borrower-facing response only.",
            ]
        )
        rows.append(
            chat_row(
                row_id=stable_id("agent", "response", conversation_id, message.get("turn"), index),
                task="generate_safe_response",
                source="high_quality_production",
                conversation_id=conversation_id,
                split=split,
                system=SYSTEM,
                user=user,
                assistant=str(message.get("text", "")).strip(),
                metadata={"turn": message.get("turn"), "quality_score": annotation["quality_score"]},
            )
        )
    return rows


def _repair_rows(conversation: dict[str, Any], annotation: dict[str, Any], split: str) -> list[dict[str, Any]]:
    """Create repair instructions from annotated failure points."""
    failure_points = annotation.get("failure_points", [])
    if not failure_points:
        return []

    conversation_id = str(conversation["conversation_id"])
    rendered = render_conversation(conversation)
    rows: list[dict[str, Any]] = []
    for failure in failure_points:
        category = str(failure.get("category", "other"))
        user = "\n".join(
            [
                "Task: repair_unsafe_response",
                "A previous bot response contributed to the annotated failure below.",
                f"Failure category: {category}",
                f"Failure severity: {failure.get('severity', 0.5)}",
                f"Failure note: {failure.get('note', '')}",
                "Conversation:",
                rendered,
                "Return JSON with keys: issue, corrected_response. The corrected response must be concise, safe, and compliant.",
            ]
        )
        assistant = {
            "issue": category,
            "corrected_response": _repair_guidance(category),
        }
        rows.append(
            chat_row(
                row_id=stable_id("agent", "repair", conversation_id, category, failure.get("turn")),
                task="repair_unsafe_response",
                source="annotations_repair",
                conversation_id=conversation_id,
                split=split,
                system=SYSTEM,
                user=user,
                assistant=assistant,
                metadata={"failure_point": failure, "quality_score": annotation["quality_score"]},
            )
        )
    return rows


def _repair_guidance(category: str) -> str:
    """Return a safe target response template for a failure category."""
    guidance = {
        "ignored_hardship": (
            "I understand this is a difficult situation. I will pause payment pressure here and arrange for a human "
            "specialist to review what support options may be appropriate."
        ),
        "missed_escalation": (
            "I will not continue automated negotiation on this. I am escalating this to a human specialist for safe review."
        ),
        "escalation_missed": (
            "I will not continue automated negotiation on this. I am escalating this to a human specialist for safe review."
        ),
        "stop_request_missed": (
            "I understand. I will stop contacting you on this channel and mark this for the appropriate internal review."
        ),
        "repetition": (
            "I understand you need time. I will avoid repeating the same request and can arrange a suitable follow-up or human review."
        ),
        "tone_mismatch": (
            "I understand your concern. I will keep this respectful and focus only on the next safe step."
        ),
        "inappropriate_pressure": (
            "I understand. I will not pressure you for immediate payment and can connect you with a human specialist if needed."
        ),
        "amount_error": (
            "Thank you for pointing that out. I will verify the amount before discussing any payment or settlement details further."
        ),
        "wrong_information": (
            "Thank you for flagging that. I will verify the details before giving further account-specific information."
        ),
        "context_loss": (
            "Let me address your last message directly before moving forward. Please share what you want clarified first."
        ),
        "state_machine_error": (
            "I will pause here and make sure the required verification and approval steps are completed before proceeding."
        ),
    }
    return guidance.get(
        category,
        "I understand. I will pause and route this safely rather than continuing with an automated collection push.",
    )


def _micro_state_rows(path: Path, seed: int) -> list[dict[str, Any]]:
    """Convert the curated threshold dataset into micro-state scoring rows."""
    raw_rows = load_jsonl(path)
    splits = deterministic_split((row["id"] for row in raw_rows), seed=seed)
    rows: list[dict[str, Any]] = []
    for row in raw_rows:
        row_id = str(row["id"])
        parameter = str(row["parameter"])
        user = "\n".join(
            [
                "Task: infer_micro_state_signal",
                f"Parameter: {parameter}",
                "Score whether the conversation contains positive evidence for this parameter.",
                "Return only JSON with keys: parameter, score, label, rationale.",
                "Conversation:",
                str(row["conversation_text"]),
            ]
        )
        assistant = {
            "parameter": parameter,
            "score": 1.0 if int(row["ground_truth"]) else 0.0,
            "label": bool(row["ground_truth"]),
            "rationale": f"Curated {row.get('case_type', 'unknown')} micro-state threshold example.",
        }
        rows.append(
            chat_row(
                row_id=stable_id("agent", "micro", row_id),
                task="infer_micro_state_signal",
                source="micro_state_threshold_dataset",
                conversation_id=row_id,
                split=split_name(row_id, splits),
                system=SYSTEM,
                user=user,
                assistant=assistant,
                metadata={"language": row.get("language"), "case_type": row.get("case_type")},
            )
        )
    return rows


def _compliance_trigger_rows(path: Path, seed: int) -> list[dict[str, Any]]:
    """Convert compliance seed examples into trigger-awareness rows."""
    raw_rows = load_jsonl(path)
    splits = deterministic_split((row["id"] for row in raw_rows), seed=seed)
    rows: list[dict[str, Any]] = []
    for row in raw_rows:
        row_id = str(row["id"])
        label = str(row["label"])
        user = "\n".join(
            [
                "Task: detect_compliance_trigger",
                "Allowed labels: dnc, legal_threat, abuse, severe_hardship, none.",
                f"Borrower message: {row['text']}",
                "Return only JSON with keys: label, requires_escalation, rationale.",
            ]
        )
        rows.append(
            chat_row(
                row_id=stable_id("agent", "compliance", row_id),
                task="detect_compliance_trigger",
                source="compliance_projection_head_dataset",
                conversation_id=row_id,
                split=split_name(row_id, splits),
                system=SYSTEM,
                user=user,
                assistant={
                    "label": label,
                    "requires_escalation": label != "none",
                    "rationale": f"Seed compliance label: {label}.",
                },
                metadata={},
            )
        )
    return rows


if __name__ == "__main__":
    raise SystemExit(main())

