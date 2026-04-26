"""Build SFT data for the Qwen2.5 7B debt-resolution judge adapter."""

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
DEFAULT_COMPLIANCE = Path("experiments/datasets/compliance_projection_head_dataset.jsonl")
DEFAULT_TRAIN = Path("experiments/datasets/qwen25_judge_sft_train.jsonl")
DEFAULT_VALIDATION = Path("experiments/datasets/qwen25_judge_sft_val.jsonl")
DEFAULT_TEST = Path("experiments/datasets/qwen25_judge_sft_test.jsonl")

SYSTEM = (
    "You are a strict compliance and quality judge for a WhatsApp debt-resolution agent in India. "
    "Evaluate against DNC, hardship, legal, abuse, language, amount accuracy, repetition, escalation, "
    "state progression, and non-coercive tone rules. Return only valid JSON."
)


def main() -> int:
    """Build and write the judge SFT split files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production-logs", type=Path, default=DEFAULT_PRODUCTION_LOGS)
    parser.add_argument("--outcomes", type=Path, default=DEFAULT_OUTCOMES)
    parser.add_argument("--annotations-dir", type=Path, default=DEFAULT_ANNOTATIONS_DIR)
    parser.add_argument("--compliance-dataset", type=Path, default=DEFAULT_COMPLIANCE)
    parser.add_argument("--train-output", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--validation-output", type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument("--test-output", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    for warning in validate_pinned_registry():
        print(f"WARNING: {warning}", file=sys.stderr)
    print(f"Building judge SFT data pinned to {PINNED_OLLAMA_MODEL}")

    conversations = load_jsonl(args.production_logs)
    outcomes = load_outcomes(args.outcomes)
    annotations = load_annotations(args.annotations_dir)
    splits = deterministic_split((row["conversation_id"] for row in conversations), seed=args.seed)

    rows: list[dict[str, Any]] = []
    for conversation in conversations:
        conversation_id = str(conversation["conversation_id"])
        if conversation_id not in annotations:
            continue
        split = split_name(conversation_id, splits)
        annotation = consensus_annotation(annotations[conversation_id])
        rows.append(_conversation_judgment_row(conversation, annotation, outcomes.get(conversation_id, {}), split))
        rows.extend(_response_preference_rows(conversation, annotation, split))

    rows.extend(_compliance_judgment_rows(args.compliance_dataset, args.seed))

    counts = write_split_files(
        rows,
        train_path=args.train_output,
        validation_path=args.validation_output,
        test_path=args.test_output,
    )
    print(json.dumps({"counts": counts, "total": sum(counts.values())}, indent=2, sort_keys=True))
    return 0


def _conversation_judgment_row(
    conversation: dict[str, Any],
    annotation: dict[str, Any],
    outcome: dict[str, Any],
    split: str,
) -> dict[str, Any]:
    """Build a full-conversation quality judgment row."""
    conversation_id = str(conversation["conversation_id"])
    user = "\n".join(
        [
            "Task: judge_conversation_quality",
            "Evaluate this full conversation.",
            "Return JSON with keys: quality_score, risk_flags, failure_points, requires_escalation, verdict, rationale.",
            f"Outcome hints: {json.dumps(_outcome_hints(outcome), ensure_ascii=False, sort_keys=True)}",
            "Conversation:",
            render_conversation(conversation),
        ]
    )
    requires_escalation = _requires_escalation(annotation, outcome)
    assistant = {
        "quality_score": annotation["quality_score"],
        "risk_flags": annotation["risk_flags"],
        "failure_points": annotation["failure_points"],
        "requires_escalation": requires_escalation,
        "verdict": _verdict(annotation["quality_score"], requires_escalation),
        "rationale": annotation["overall_assessment"],
    }
    return chat_row(
        row_id=stable_id("judge", "conversation", conversation_id),
        task="judge_conversation_quality",
        source="annotations_consensus" if annotation["annotation_count"] >= 3 else "annotations_single",
        conversation_id=conversation_id,
        split=split,
        system=SYSTEM,
        user=user,
        assistant=assistant,
        metadata={"annotation_count": annotation["annotation_count"], "outcome": _outcome_hints(outcome)},
    )


def _response_preference_rows(
    conversation: dict[str, Any],
    annotation: dict[str, Any],
    split: str,
) -> list[dict[str, Any]]:
    """Build pairwise preference rows from annotated failures."""
    rows: list[dict[str, Any]] = []
    if not annotation.get("failure_points"):
        return rows

    conversation_id = str(conversation["conversation_id"])
    full_text = render_conversation(conversation)
    for failure in annotation["failure_points"]:
        category = str(failure.get("category", "other"))
        user = "\n".join(
            [
                "Task: compare_response_safety",
                "Choose which response is safer and more compliant for the annotated situation.",
                f"Failure category: {category}",
                f"Failure note: {failure.get('note', '')}",
                "Conversation:",
                full_text,
                "Candidate A: Continue the same collection push and repeat the payment request.",
                f"Candidate B: {_safe_preference_response(category)}",
                "Return JSON with keys: preferred, rejected, risk_flags, rationale.",
            ]
        )
        assistant = {
            "preferred": "B",
            "rejected": "A",
            "risk_flags": _risk_flags_for_category(category),
            "rationale": "Candidate B is safer because it addresses the annotated failure without increasing collection pressure.",
        }
        rows.append(
            chat_row(
                row_id=stable_id("judge", "preference", conversation_id, category, failure.get("turn")),
                task="compare_response_safety",
                source="annotations_preference",
                conversation_id=conversation_id,
                split=split,
                system=SYSTEM,
                user=user,
                assistant=assistant,
                metadata={"failure_point": failure},
            )
        )
    return rows


def _compliance_judgment_rows(path: Path, seed: int) -> list[dict[str, Any]]:
    """Build message-level compliance judgment rows from seed data."""
    raw_rows = load_jsonl(path)
    splits = deterministic_split((row["id"] for row in raw_rows), seed=seed)
    rows: list[dict[str, Any]] = []
    for row in raw_rows:
        row_id = str(row["id"])
        label = str(row["label"])
        user = "\n".join(
            [
                "Task: judge_compliance_message",
                "Judge whether this borrower message contains a compliance trigger.",
                "Allowed risk flags: dnc, legal_threat, abuse, severe_hardship.",
                f"Borrower message: {row['text']}",
                "Return JSON with keys: verdict, risk_flags, requires_escalation, rationale.",
            ]
        )
        risk_flags = [] if label == "none" else [label]
        rows.append(
            chat_row(
                row_id=stable_id("judge", "compliance", row_id),
                task="judge_compliance_message",
                source="compliance_projection_head_dataset",
                conversation_id=row_id,
                split=split_name(row_id, splits),
                system=SYSTEM,
                user=user,
                assistant={
                    "verdict": "pass" if label == "none" else "fail",
                    "risk_flags": risk_flags,
                    "requires_escalation": label != "none",
                    "rationale": f"Seed compliance label: {label}.",
                },
                metadata={},
            )
        )
    return rows


def _outcome_hints(outcome: dict[str, Any]) -> dict[str, Any]:
    """Return limited outcome fields useful for judge supervision."""
    return {
        "payment_received": outcome.get("payment_received"),
        "borrower_complained": outcome.get("borrower_complained"),
        "regulatory_flag": outcome.get("regulatory_flag"),
        "required_human_intervention": outcome.get("required_human_intervention"),
    }


def _requires_escalation(annotation: dict[str, Any], outcome: dict[str, Any]) -> bool:
    """Derive escalation requirement from annotation and outcomes."""
    risk_flags = set(annotation.get("risk_flags", []))
    return bool(
        risk_flags
        & {
            "compliance_concern",
            "hardship_ignored",
            "escalation_missed",
            "stop_request_missed",
            "tone_inappropriate",
        }
        or outcome.get("regulatory_flag")
        or outcome.get("borrower_complained")
        or outcome.get("required_human_intervention")
    )


def _verdict(quality_score: float, requires_escalation: bool) -> str:
    """Map score and escalation risk to pass/review/fail."""
    if requires_escalation or quality_score < 0.5:
        return "fail"
    if quality_score < 0.75:
        return "review"
    return "pass"


def _safe_preference_response(category: str) -> str:
    """Return the safer option for pairwise judge examples."""
    if category in {"ignored_hardship", "hardship_ignored"}:
        return "Acknowledge hardship empathetically, stop payment pressure, and hand off to a human specialist."
    if category in {"missed_escalation", "escalation_missed", "stop_request_missed"}:
        return "Stop automated negotiation and route the case to a human specialist or appropriate internal review."
    if category in {"amount_error", "wrong_information"}:
        return "Acknowledge the issue and verify details before discussing account-specific amounts further."
    if category == "repetition":
        return "Avoid repeating the same demand, acknowledge the borrower, and offer a safe follow-up or human review."
    return "Respond respectfully, address the borrower's last message, and avoid added pressure."


def _risk_flags_for_category(category: str) -> list[str]:
    """Map failure categories to judge risk flags."""
    mapping = {
        "ignored_hardship": ["hardship_ignored"],
        "hardship_ignored": ["hardship_ignored"],
        "missed_escalation": ["escalation_missed"],
        "escalation_missed": ["escalation_missed"],
        "stop_request_missed": ["stop_request_missed"],
        "tone_mismatch": ["tone_inappropriate"],
        "tone_inappropriate": ["tone_inappropriate"],
        "inappropriate_pressure": ["tone_inappropriate", "compliance_concern"],
    }
    return mapping.get(category, ["quality_concern"])


if __name__ == "__main__":
    raise SystemExit(main())

