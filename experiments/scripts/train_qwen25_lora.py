"""Train a QLoRA adapter for the pinned Qwen2.5 7B experiment datasets."""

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
    PINNED_HF_MODEL,
    PINNED_OLLAMA_MODEL,
    load_experiment_config,
    load_jsonl,
    validate_pinned_registry,
)


DEFAULT_AGENT_CONFIG = Path("experiments/configs/qwen2.5_7b_agent_lora.yaml")


def main() -> int:
    """Train a LoRA adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_AGENT_CONFIG)
    parser.add_argument("--dry-run", action="store_true", help="Validate config/data without importing ML deps.")
    args = parser.parse_args()

    config = load_experiment_config(args.config)
    _assert_pinned_model(config)
    for warning in validate_pinned_registry():
        print(f"WARNING: {warning}", file=sys.stderr)

    train_path = Path(config["data"]["train_output"])
    validation_path = Path(config["data"]["validation_output"])
    train_rows = load_jsonl(train_path)
    validation_rows = load_jsonl(validation_path)
    summary = {
        "base_model": config["base_model"],
        "train_path": str(train_path),
        "validation_path": str(validation_path),
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "adapter_dir": config["outputs"]["adapter_dir"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))

    if args.dry_run:
        return 0
    return _train(config, train_rows, validation_rows)


def _train(config: dict[str, Any], train_rows: list[dict[str, Any]], validation_rows: list[dict[str, Any]]) -> int:
    """Run supervised fine-tuning with lazy ML imports."""
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
        from trl import SFTTrainer
    except ImportError as exc:
        raise SystemExit(
            "Training dependencies are missing. Install: "
            "transformers datasets peft accelerate bitsandbytes trl torch"
        ) from exc

    _validate_training_hardware(config, torch)

    training = config["training"]
    tokenizer = AutoTokenizer.from_pretrained(PINNED_HF_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        PINNED_HF_MODEL,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
    )

    peft_config = LoraConfig(
        r=int(training["lora_rank"]),
        lora_alpha=int(training["lora_alpha"]),
        lora_dropout=float(training["lora_dropout"]),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(training["target_modules"]),
    )
    output_dir = str(config["outputs"]["adapter_dir"])
    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=float(training["epochs"]),
        per_device_train_batch_size=int(training["batch_size"]),
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
        learning_rate=float(training["learning_rate"]),
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        bf16=True,
        report_to=[],
        load_best_model_at_end=False,
    )
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=args,
        peft_config=peft_config,
        train_dataset=Dataset.from_list([{"text": _format_chat(row, tokenizer)} for row in train_rows]),
        eval_dataset=Dataset.from_list([{"text": _format_chat(row, tokenizer)} for row in validation_rows]),
        dataset_text_field="text",
        max_seq_length=int(training["max_seq_length"]),
    )
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    return 0


def _validate_training_hardware(config: dict[str, Any], torch: Any) -> None:
    """Fail early when the configured training method is not viable locally."""
    method = str(config["training"].get("method", "qlora")).casefold()
    if method != "qlora":
        return
    if torch.cuda.is_available():
        return

    mps_available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    detected = "Apple MPS" if mps_available else "CPU-only"
    raise SystemExit(
        "This experiment is configured for QLoRA with bitsandbytes 4-bit loading, "
        "which requires a CUDA GPU with enough VRAM for Qwen2.5 7B. "
        f"Detected environment: {detected}. "
        "Do not run this QLoRA config locally on Mac/CPU. Train on a CUDA GPU machine, "
        "then export the merged/quantized GGUF back into Ollama."
    )


def _format_chat(row: dict[str, Any], tokenizer: Any) -> str:
    """Render a chat row using the Qwen tokenizer chat template."""
    return tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)


def _assert_pinned_model(config: dict[str, Any]) -> None:
    """Fail if the config is not pinned to Qwen2.5 7B."""
    base_model = config.get("base_model", {})
    if base_model.get("ollama_name") != PINNED_OLLAMA_MODEL:
        raise ValueError(f"config must pin ollama model to {PINNED_OLLAMA_MODEL}")
    if base_model.get("hf_name") != PINNED_HF_MODEL:
        raise ValueError(f"config must pin HF model to {PINNED_HF_MODEL}")


if __name__ == "__main__":
    raise SystemExit(main())
