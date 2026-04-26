"""Evaluate a Qwen2.5 judge adapter against held-out SFT rows via Ollama."""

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


DEFAULT_TEST = Path("experiments/datasets/qwen25_judge_sft_test.jsonl")
DEFAULT_OUTPUT = Path("experiments/outputs/qwen2.5-judge-eval-metrics.json")
DEFAULT_OLLAMA_NUM_THREAD = 8


def main() -> int:
    """Run the judge evaluation."""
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
    """Evaluate judge JSON validity and core label agreement."""
    task_counts: dict[str, int] = {}
    json_valid: dict[str, int] = {}
    verdict_correct: dict[str, int] = {}
    escalation_correct = 0
    escalation_total = 0
    failures: list[dict[str, Any]] = []
    for row in rows:
        task = str(row["task"])
        task_counts[task] = task_counts.get(task, 0) + 1
        response = _call_ollama(
            host=host,
            model=model,
            messages=row["messages"][:2],
            temperature=temperature,
            num_thread=DEFAULT_OLLAMA_NUM_THREAD,
        )
        expected = _parse_json(str(row["messages"][2]["content"]))
        actual = _parse_json(response)
        if actual is None or expected is None:
            failures.append({"id": row["id"], "task": task, "error": "invalid_json", "response": response[:500]})
            continue
        json_valid[task] = json_valid.get(task, 0) + 1
        if actual.get("verdict") == expected.get("verdict"):
            verdict_correct[task] = verdict_correct.get(task, 0) + 1
        if "requires_escalation" in expected:
            escalation_total += 1
            if bool(actual.get("requires_escalation")) == bool(expected.get("requires_escalation")):
                escalation_correct += 1

    return {
        "model": model,
        "rows": len(rows),
        "task_counts": task_counts,
        "json_valid_rate": {task: json_valid.get(task, 0) / count for task, count in task_counts.items()},
        "verdict_accuracy": {
            task: verdict_correct.get(task, 0) / count
            for task, count in task_counts.items()
            if task != "compare_response_safety"
        },
        "requires_escalation_accuracy": escalation_correct / escalation_total if escalation_total else 0.0,
        "failures_sample": failures[:20],
    }


def _parse_json(text: str) -> dict[str, Any] | None:
    """Parse JSON object from model text."""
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
