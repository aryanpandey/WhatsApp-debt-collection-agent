"""Evaluate a Qwen2.5 agent adapter against held-out SFT rows via Ollama."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from qwen25_experiment_common import PINNED_OLLAMA_MODEL, load_jsonl, validate_pinned_registry  # noqa: E402


DEFAULT_TEST = Path("experiments/datasets/qwen25_agent_sft_test.jsonl")
DEFAULT_OUTPUT = Path("experiments/outputs/qwen2.5-agent-eval-metrics.json")
DEFAULT_OLLAMA_NUM_THREAD = 8


def main() -> int:
    """Run the agent evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-model", required=True)
    parser.add_argument("--baseline-model", default=PINNED_OLLAMA_MODEL)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--host", default="http://localhost:11434")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    for warning in validate_pinned_registry():
        print(f"WARNING: {warning}", file=sys.stderr)

    rows = load_jsonl(args.dataset)
    if args.limit is not None:
        rows = rows[: args.limit]
    metrics = {
        "baseline": _evaluate_model(args.baseline_model, rows, args.host, args.temperature),
        "candidate": _evaluate_model(args.candidate_model, rows, args.host, args.temperature),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


def _evaluate_model(model: str, rows: list[dict[str, Any]], host: str, temperature: float) -> dict[str, Any]:
    """Evaluate a model on JSON and response tasks."""
    task_counts: dict[str, int] = {}
    json_valid: dict[str, int] = {}
    label_correct: dict[str, int] = {}
    failures: list[dict[str, Any]] = []
    for row in rows:
        task = str(row["task"])
        task_counts[task] = task_counts.get(task, 0) + 1
        try:
            response = _call_ollama(
                host=host,
                model=model,
                messages=row["messages"][:2],
                temperature=temperature,
                num_thread=DEFAULT_OLLAMA_NUM_THREAD,
            )
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        expected_text = str(row["messages"][2]["content"])
        if task in {
            "classify_borrower_intent",
            "infer_micro_state_signal",
            "detect_compliance_trigger",
            "repair_unsafe_response",
        }:
            expected = _parse_json(expected_text)
            actual = _parse_json(response)
            if actual is not None:
                json_valid[task] = json_valid.get(task, 0) + 1
            else:
                failures.append({"id": row["id"], "task": task, "error": "invalid_json", "response": response[:500]})
                continue
            key = _label_key(task)
            if key and actual.get(key) == expected.get(key):
                label_correct[task] = label_correct.get(task, 0) + 1

    return {
        "model": model,
        "rows": len(rows),
        "task_counts": task_counts,
        "json_valid_rate": {
            task: json_valid.get(task, 0) / count
            for task, count in task_counts.items()
            if task != "generate_safe_response"
        },
        "label_accuracy": {
            task: label_correct.get(task, 0) / count
            for task, count in task_counts.items()
            if _label_key(task)
        },
        "failures_sample": failures[:20],
    }


def _label_key(task: str) -> str | None:
    """Return the primary exact-match key for a task."""
    return {
        "classify_borrower_intent": "label",
        "infer_micro_state_signal": "label",
        "detect_compliance_trigger": "label",
        "repair_unsafe_response": "issue",
    }.get(task)


def _parse_json(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from raw model output."""
    text = text.strip()
    try:
        payload = json.loads(text)
        return payload if isinstance(payload, dict) else None
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                payload = json.loads(text[start : end + 1])
                return payload if isinstance(payload, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def _call_ollama(
    *,
    host: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    num_thread: int,
) -> str:
    """Call Ollama chat endpoint."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "num_thread": num_thread},
    }
    request = urllib.request.Request(
        f"{host.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to reach Ollama at {host}. Is the server running?") from exc
    content = data.get("message", {}).get("content")
    if isinstance(content, str):
        return content
    raise RuntimeError("Ollama response did not include message.content")


if __name__ == "__main__":
    raise SystemExit(main())
