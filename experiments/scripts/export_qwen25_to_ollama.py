"""Create an Ollama Modelfile for a merged Qwen2.5 7B fine-tune GGUF."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def main() -> int:
    """Write a Modelfile and optionally run `ollama create`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf-path", type=Path, required=True)
    parser.add_argument("--ollama-name", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--create", action="store_true", help="Run ollama create after writing the Modelfile.")
    args = parser.parse_args()

    modelfile = write_modelfile(gguf_path=args.gguf_path, ollama_name=args.ollama_name, output_dir=args.output_dir)
    print(f"Create command: ollama create {args.ollama_name} -f {modelfile}")
    if args.create:
        subprocess.run(["ollama", "create", args.ollama_name, "-f", str(modelfile)], check=True)
    return 0


def write_modelfile(*, gguf_path: Path, ollama_name: str, output_dir: Path) -> Path:
    """Write the Ollama Modelfile and return its path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    modelfile = output_dir / "Modelfile"
    modelfile.write_text(_modelfile(gguf_path), encoding="utf-8")
    print(f"Wrote {modelfile} for {ollama_name}")
    return modelfile


def _modelfile(gguf_path: Path) -> str:
    """Return an Ollama Modelfile for Qwen2.5 chat formatting."""
    return f'''FROM {gguf_path}

PARAMETER temperature 0.2
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.08
PARAMETER num_thread 8

TEMPLATE """{{{{ if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ end }}}}{{{{ if .Prompt }}}}<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
{{{{ .Response }}}}"""

SYSTEM """You are a compliant WhatsApp debt-resolution assistant in India. Follow state, verification, amount, language, hardship, DNC, legal, abuse, and escalation guardrails exactly."""
'''


if __name__ == "__main__":
    raise SystemExit(main())
