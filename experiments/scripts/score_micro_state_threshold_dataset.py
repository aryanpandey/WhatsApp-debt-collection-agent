"""Score conversation-level micro-state examples with a local Ollama model."""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from datetime import datetime, timezone
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm


DEFAULT_MODEL = "qwen2.5-7b-agent-debt:v0.1"
DEFAULT_HOST = "http://localhost:11434"
MAX_OLLAMA_RETRIES = 3
HEARTBEAT_SECONDS = 30


def log(message: str) -> None:
    """Print a timestamped experiment log line."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    tqdm.write(f"[{timestamp}] {message}")


@dataclass(frozen=True, slots=True)
class ScoredConversation:
    """A scored conversation row ready for downstream threshold analysis."""

    id: str
    parameter: str
    case_type: str
    ground_truth: int
    score: float


def load_rows(path: Path) -> list[dict[str, Any]]:
    """Load JSONL rows from disk."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_completed_ids(path: Path) -> set[str]:
    """Load already-scored conversation IDs from an output JSONL file."""
    completed: set[str] = set()
    if not path.exists():
        return completed

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            conversation_id = payload.get("id")
            if isinstance(conversation_id, str) and conversation_id:
                completed.add(conversation_id)
    return completed


def build_prompt(row: dict[str, Any]) -> list[dict[str, str]]:
    """Build an Ollama chat prompt for one conversation."""
    conversation_text = row["conversation_text"]
    parameter = row["parameter"]
    return [
        {
            "role": "system",
            "content": (
                "You are scoring borrower conversations for micro-state evidence. "
                "Return only valid JSON. Do not classify with a threshold. "
                "Do not explain your reasoning unless asked. "
                "Your job is to produce a single continuous score in [0, 1] for how strongly "
                f"the conversation indicates {parameter}."
            ),
        },
        {
            "role": "user",
            "content": (
                "Score the conversation below for the requested parameter.\n\n"
                f"Parameter: {parameter}\n"
                "Scoring guidance:\n"
                "- 0.00 means no evidence.\n"
                "- 1.00 means extremely strong evidence.\n"
                "- Use intermediate values in increments of 0.05 when the evidence is mixed or ambiguous.\n"
                "- Consider all turns together. Do not use a hard threshold.\n\n"
                "Conversation:\n"
                f"{conversation_text}\n\n"
                "Return JSON in this exact shape:\n"
                '{"score": 0.0, "notes": "optional short note"}'
            ),
        },
    ]


def extract_score(response_text: str) -> tuple[float, str]:
    """Parse a floating-point score from a JSON response."""
    payload = json.loads(response_text)
    if "score" not in payload:
        raise ValueError("Model response did not include a score field.")
    score = float(payload["score"])
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"Score must be between 0 and 1, got {score}.")
    return score, response_text


def call_ollama(
    *,
    host: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    num_thread: int,
) -> str:
    """Call the Ollama chat endpoint and return the raw content string."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": temperature,
            "num_thread": num_thread,
        },
    }
    request = urllib.request.Request(
        f"{host.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Failed to reach Ollama at {host}. Is the Ollama server running?"
        ) from exc

    message = data.get("message", {})
    content = message.get("content")
    if isinstance(content, str) and content:
        return content
    response_text = data.get("response")
    if isinstance(response_text, str) and response_text:
        return response_text
    raise RuntimeError("Ollama response did not include message.content.")


def call_ollama_with_retries(
    *,
    host: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    num_thread: int,
    max_retries: int = MAX_OLLAMA_RETRIES,
) -> str | None:
    """Call Ollama and retry when the response is empty."""
    last_error: RuntimeError | None = None
    for attempt in range(1, max_retries + 2):
        try:
            return call_ollama(
                host=host,
                model=model,
                messages=messages,
                temperature=temperature,
                num_thread=num_thread,
            )
        except RuntimeError as exc:
            last_error = exc
            if "did not include message.content" not in str(exc):
                raise
            if attempt <= max_retries:
                tqdm.write(
                    f"Empty Ollama response on attempt {attempt}/{max_retries + 1}; retrying."
                )
                continue
            tqdm.write(
                f"Empty Ollama response after {max_retries + 1} attempts; skipping example."
            )
            return None
    if last_error is not None:
        raise last_error
    return None


def call_ollama_with_heartbeat(
    *,
    host: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    num_thread: int,
    heartbeat_seconds: int = HEARTBEAT_SECONDS,
) -> str | None:
    """Call Ollama while periodically logging that the request is still running."""
    stop_event = threading.Event()

    def heartbeat_loop() -> None:
        while not stop_event.wait(heartbeat_seconds):
            log("Ollama request still running...")

    heartbeat_thread = threading.Thread(target=heartbeat_loop, daemon=True)
    started_at = time.monotonic()
    log("starting Ollama request")
    heartbeat_thread.start()
    try:
        return call_ollama_with_retries(
            host=host,
            model=model,
            messages=messages,
            temperature=temperature,
            num_thread=num_thread,
        )
    finally:
        stop_event.set()
        heartbeat_thread.join(timeout=1.0)
        elapsed_seconds = time.monotonic() - started_at
        log(f"finished Ollama request after {elapsed_seconds:.1f}s")


def score_dataset(
    *,
    input_path: Path,
    output_path: Path,
    model: str,
    host: str,
    temperature: float,
    num_thread: int,
    limit: int | None,
    overwrite: bool,
) -> list[ScoredConversation]:
    """Score every conversation row and persist the raw scores."""
    rows = load_rows(input_path)
    if limit is not None:
        rows = rows[:limit]

    completed_ids = set() if overwrite else load_completed_ids(output_path)
    scored: list[ScoredConversation] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pending: list[tuple[int, dict[str, Any]]] = [
        (index, row)
        for index, row in enumerate(rows, start=1)
        if row["id"] not in completed_ids
    ]
    if not pending:
        tqdm.write("No pending conversations to score.")
        return scored

    mode = "a" if output_path.exists() and not overwrite else "w"
    if overwrite:
        completed_ids.clear()
    stored_count = len(completed_ids)
    with output_path.open(mode, encoding="utf-8") as handle:
        with tqdm(
            pending,
            total=len(pending),
            desc=f"Scoring ({stored_count} already stored)",
            unit="conv",
        ) as progress:
            for conversation_number, row in progress:
                tqdm.write("")
                tqdm.write(
                    f"=== {conversation_number}/{len(rows)} | {row['id']} | {row['parameter']} | {row['case_type']} ==="
                )
                tqdm.write(row["conversation_text"])
                tqdm.write("Model output:")
                raw_response = call_ollama_with_heartbeat(
                    host=host,
                    model=model,
                    messages=build_prompt(row),
                    temperature=temperature,
                    num_thread=num_thread,
                )
                if raw_response is None:
                    continue
                score, _ = extract_score(raw_response)
                record = ScoredConversation(
                    id=row["id"],
                    parameter=row["parameter"],
                    case_type=row["case_type"],
                    ground_truth=int(row["ground_truth"]),
                    score=score,
                )
                scored.append(record)
                handle.write(
                    json.dumps(
                        {
                            "conversation_number": conversation_number,
                            "id": record.id,
                            "parameter": record.parameter,
                            "case_type": record.case_type,
                            "ground_truth": record.ground_truth,
                            "score": record.score,
                        },
                        ensure_ascii=True,
                    )
                    + "\n"
                )
                handle.flush()
                try:
                    os.fsync(handle.fileno())
                except OSError:
                    pass
                stored_count += 1
                progress.set_description(f"Scoring ({stored_count} already stored)")
    return scored


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("experiments/datasets/micro_state_threshold_dataset.jsonl"),
        help="Input conversation dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/outputs/micro_state_threshold_scores_qwen3.5-4b-q8_0.jsonl"),
        help="Output JSONL path for raw scores.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Ollama model name to use.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=DEFAULT_HOST,
        help="Ollama server host.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for Ollama.",
    )
    parser.add_argument(
        "--num-thread",
        type=int,
        default=8,
        help="Requested CPU thread count for Ollama.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of rows to score.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ignore existing output and start a fresh scoring run.",
    )
    args = parser.parse_args()

    score_dataset(
        input_path=args.input,
        output_path=args.output,
        model=args.model,
        host=args.host,
        temperature=args.temperature,
        num_thread=args.num_thread,
        limit=args.limit,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
