"""Run local MLX-LM LoRA training for the Qwen2.5 7B experiment."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from qwen25_experiment_common import PINNED_OLLAMA_MODEL, load_experiment_config, validate_pinned_registry  # noqa: E402


DEFAULT_AGENT_CONFIG = Path("experiments/configs/qwen2.5_7b_agent_lora.yaml")


def main() -> int:
    """Build and optionally execute the `mlx_lm.lora` training command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_AGENT_CONFIG)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-registry-check", action="store_true")
    args = parser.parse_args()

    config = load_experiment_config(args.config)
    _validate_mlx_config(config)
    if not args.skip_registry_check:
        for warning in validate_pinned_registry():
            print(f"WARNING: {warning}", file=sys.stderr)

    training_plan = _training_plan(config)
    summary = {
        "base_ollama_model": PINNED_OLLAMA_MODEL,
        "mlx_model": config["base_model"]["mlx_name"],
        "data_dir": config["data"]["mlx_data_dir"],
        "adapter_dir": config["outputs"]["mlx_adapter_dir"],
        "resume_adapter_file": (
            str(training_plan.resume_checkpoint.path)
            if training_plan.resume_checkpoint
            else None
        ),
        "resume_from_iteration": (
            training_plan.resume_checkpoint.iteration
            if training_plan.resume_checkpoint
            else 0
        ),
        "run_iters": training_plan.iters,
        "target_total_iters": int(config["training"]["iters"]),
        "command": training_plan.command,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.dry_run:
        return 0

    cli = _resolve_cli("mlx_lm.lora")
    if cli is None:
        raise SystemExit(
            'Missing MLX-LM CLI. Install with: .venv/bin/python -m pip install "mlx-lm[train]"'
        )
    training_plan.command[0] = str(cli)
    with tempfile.TemporaryDirectory(prefix="mlx_lora_resume_") as backup_dir:
        backup_path = Path(backup_dir)
        if training_plan.resume_checkpoint is not None:
            _backup_numbered_checkpoints(training_plan.adapter_dir, backup_path)
        try:
            subprocess.run(training_plan.command, check=True)
            if training_plan.resume_checkpoint is not None:
                _renumber_resumed_checkpoints(training_plan, backup_path)
        finally:
            if training_plan.resume_checkpoint is not None:
                _restore_numbered_checkpoints(training_plan.adapter_dir, backup_path)
    return 0


def _validate_mlx_config(config: dict) -> None:
    """Fail if the config is not using the local MLX training method."""
    if config["training"].get("method") != "mlx_lora":
        raise ValueError("MLX wrapper requires training.method: mlx_lora")
    if "mlx_name" not in config["base_model"]:
        raise ValueError("base_model.mlx_name is required")


class TrainingPlan:
    """MLX training command and resume metadata."""

    def __init__(
        self,
        command: list[str],
        iters: int,
        resume_checkpoint: "AdapterCheckpoint | None",
        adapter_dir: Path,
        save_every: int,
    ) -> None:
        self.command = command
        self.iters = iters
        self.resume_checkpoint = resume_checkpoint
        self.adapter_dir = adapter_dir
        self.save_every = save_every


def _training_plan(config: dict) -> TrainingPlan:
    """Return the MLX-LM LoRA training plan."""
    training = config["training"]
    adapter_dir = Path(config["outputs"]["mlx_adapter_dir"])
    resume_checkpoint = (
        _latest_adapter_checkpoint(adapter_dir)
        if training.get("resume_from_latest_checkpoint")
        else None
    )
    iters = int(training["iters"])
    if resume_checkpoint is not None:
        remaining_iters = iters - resume_checkpoint.iteration
        if remaining_iters <= 0:
            raise ValueError(
                f"latest checkpoint is already at iteration {resume_checkpoint.iteration}; "
                f"configured total is {iters}"
            )
        iters = remaining_iters

    command = [
        "mlx_lm.lora",
        "--model",
        str(config["base_model"]["mlx_name"]),
        "--train",
        "--data",
        str(config["data"]["mlx_data_dir"]),
        "--adapter-path",
        str(adapter_dir),
        "--iters",
        str(iters),
        "--steps-per-eval",
        str(training["steps_per_eval"]),
        "--val-batches",
        str(training["val_batches"]),
        "--batch-size",
        str(training["batch_size"]),
        "--learning-rate",
        str(training["learning_rate"]),
        "--max-seq-length",
        str(training["max_seq_length"]),
        "--grad-checkpoint",
        "--mask-prompt",
    ]
    save_every = int(training.get("save_every", 100))
    if "save_every" in training:
        command.extend(["--save-every", str(save_every)])
    if resume_checkpoint is not None:
        command.extend(["--resume-adapter-file", str(resume_checkpoint.path)])
    return TrainingPlan(
        command=command,
        iters=iters,
        resume_checkpoint=resume_checkpoint,
        adapter_dir=adapter_dir,
        save_every=save_every,
    )


class AdapterCheckpoint:
    """Saved adapter checkpoint with its training iteration."""

    def __init__(self, iteration: int, path: Path) -> None:
        self.iteration = iteration
        self.path = path


def _latest_adapter_checkpoint(adapter_dir: Path) -> AdapterCheckpoint | None:
    """Return the highest numbered MLX adapter checkpoint in an output directory."""
    pattern = re.compile(r"^(?P<iteration>\d{7})_adapters\.safetensors$")
    checkpoints: list[AdapterCheckpoint] = []
    for path in adapter_dir.glob("*_adapters.safetensors"):
        match = pattern.match(path.name)
        if match is None:
            continue
        checkpoints.append(
            AdapterCheckpoint(iteration=int(match.group("iteration")), path=path)
        )
    if not checkpoints:
        return None
    return max(checkpoints, key=lambda checkpoint: checkpoint.iteration)


def _backup_numbered_checkpoints(adapter_dir: Path, backup_dir: Path) -> None:
    """Copy existing numbered checkpoints before MLX writes resumed snapshots."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    for checkpoint in adapter_dir.glob("*_adapters.safetensors"):
        shutil.copy2(checkpoint, backup_dir / checkpoint.name)


def _restore_numbered_checkpoints(adapter_dir: Path, backup_dir: Path) -> None:
    """Restore original numbered checkpoints after MLX writes resumed snapshots."""
    for checkpoint in backup_dir.glob("*_adapters.safetensors"):
        shutil.copy2(checkpoint, adapter_dir / checkpoint.name)


def _renumber_resumed_checkpoints(plan: TrainingPlan, backup_dir: Path) -> None:
    """Persist resumed-run checkpoints with absolute iteration numbers."""
    if plan.resume_checkpoint is None:
        return

    generated_dir = backup_dir / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    for iteration in range(plan.save_every, plan.iters + 1, plan.save_every):
        source = plan.adapter_dir / f"{iteration:07d}_adapters.safetensors"
        if not source.exists():
            continue
        absolute_iteration = plan.resume_checkpoint.iteration + iteration
        generated = generated_dir / f"{absolute_iteration:07d}_adapters.safetensors"
        shutil.copy2(source, generated)

    _restore_numbered_checkpoints(plan.adapter_dir, backup_dir)
    for generated in generated_dir.glob("*_adapters.safetensors"):
        shutil.copy2(generated, plan.adapter_dir / generated.name)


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
