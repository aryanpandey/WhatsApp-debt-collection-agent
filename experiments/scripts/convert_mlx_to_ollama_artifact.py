"""Fuse an MLX LoRA adapter to GGUF and create an Ollama artifact."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from export_qwen25_to_ollama import write_modelfile  # noqa: E402
from qwen25_experiment_common import load_experiment_config  # noqa: E402


DEFAULT_AGENT_CONFIG = Path("experiments/configs/qwen2.5_7b_agent_lora.yaml")


def main() -> int:
    """Fuse MLX adapter and write/create an Ollama model artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_AGENT_CONFIG)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-fuse", action="store_true", help="Only write/create the Ollama Modelfile.")
    parser.add_argument("--create", action="store_true", help="Run `ollama create` after writing the Modelfile.")
    args = parser.parse_args()

    config = load_experiment_config(args.config)
    model = str(config["base_model"]["mlx_name"])
    adapter_path = Path(config["outputs"]["mlx_adapter_dir"])
    gguf_path = Path(config["outputs"]["gguf_path"])
    ollama_dir = Path(config["outputs"]["ollama_dir"])
    ollama_name = str(config["outputs"]["ollama_name"])

    fuse_command = [
        "mlx_lm.fuse",
        "--model",
        model,
        "--adapter-path",
        str(adapter_path),
        "--export-gguf",
        "--gguf-path",
        str(gguf_path),
    ]
    create_command = ["ollama", "create", ollama_name, "-f", str(ollama_dir / "Modelfile")]
    print(
        json.dumps(
            {
                "fuse_command": fuse_command,
                "modelfile_dir": str(ollama_dir),
                "gguf_path": str(gguf_path),
                "create_command": create_command,
            },
            indent=2,
            sort_keys=True,
        )
    )
    if args.dry_run:
        return 0

    if not args.skip_fuse:
        cli = _resolve_cli("mlx_lm.fuse")
        if cli is None:
            raise SystemExit('Missing MLX-LM CLI. Install with: .venv/bin/python -m pip install "mlx-lm[train]"')
        fuse_command[0] = str(cli)
        gguf_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(fuse_command, check=True)

    modelfile = write_modelfile(gguf_path=gguf_path, ollama_name=ollama_name, output_dir=ollama_dir)
    if args.create:
        if shutil.which("ollama") is None:
            raise SystemExit("Missing Ollama CLI.")
        subprocess.run(["ollama", "create", ollama_name, "-f", str(modelfile)], check=True)
    return 0


def _resolve_cli(name: str) -> Path | None:
    """Resolve a console script from PATH or next to the active Python executable."""
    path = shutil.which(name)
    if path:
        return Path(path)
    venv_candidate = Path(sys.executable).resolve().parent / name
    if venv_candidate.exists():
        return venv_candidate
    return None


if __name__ == "__main__":
    raise SystemExit(main())
