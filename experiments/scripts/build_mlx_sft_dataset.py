"""Convert generated Qwen2.5 SFT rows into clean MLX-LM chat datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from qwen25_experiment_common import load_experiment_config, load_jsonl, write_jsonl  # noqa: E402


DEFAULT_AGENT_CONFIG = Path("experiments/configs/qwen2.5_7b_agent_lora.yaml")


def main() -> int:
    """Write MLX `train.jsonl`, `valid.jsonl`, and `test.jsonl` files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_AGENT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional cap per split for quick local smoke tests.",
    )
    args = parser.parse_args()

    config = load_experiment_config(args.config)
    output_dir = args.output_dir or Path(config["data"]["mlx_data_dir"])
    split_paths = {
        "train": Path(config["data"]["train_output"]),
        "valid": Path(config["data"]["validation_output"]),
        "test": Path(config["data"]["test_output"]),
    }
    counts: dict[str, int] = {}
    for mlx_name, source_path in split_paths.items():
        rows = [_mlx_chat_row(row) for row in load_jsonl(source_path)]
        if args.max_rows is not None:
            rows = rows[: args.max_rows]
        counts[mlx_name] = write_jsonl(output_dir / f"{mlx_name}.jsonl", rows)

    print(json.dumps({"output_dir": str(output_dir), "counts": counts}, indent=2, sort_keys=True))
    return 0


def _mlx_chat_row(row: dict[str, Any]) -> dict[str, Any]:
    """Return the minimal MLX chat-row schema."""
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError(f"row does not contain a valid messages list: {row.get('id')}")
    return {"messages": messages}


if __name__ == "__main__":
    raise SystemExit(main())

