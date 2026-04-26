# Qwen2.5 7B Fine-Tuning Experiment

This experiment fine-tunes the Qwen2.5 7B model used by the production code default:

- Ollama base: `qwen2.5:7b-instruct-q4_0`
- Hugging Face base: `Qwen/Qwen2.5-7B-Instruct`
- MLX local training base: `mlx-community/Qwen2.5-7B-Instruct-4bit`

The experiment intentionally trains two separate adapters:

- Agent adapter: improves classification, micro-state inference, safe response generation, and response repair.
- Judge adapter: evaluates conversation quality, compliance risk, escalation need, and failure points.

Do not train or evaluate these runs against `qwen3.5` registry values. The preflight scripts warn if `data/conversation_agent.sqlite3` has drifted from the pinned Qwen2.5 base.

## Install Local MLX Training Dependencies

For local Mac training, use MLX instead of the CUDA/bitsandbytes Hugging Face path:

```bash
.venv/bin/python -m pip install "mlx-lm[train]"
```

Run MLX training from a normal macOS terminal session with Metal GPU access. Headless or sandboxed shells can fail with `No Metal device available`.

The Hugging Face/PEFT QLoRA script remains available for CUDA machines, but it is not the recommended local path.

## Build SFT Datasets

```bash
.venv/bin/python experiments/scripts/build_agent_sft_dataset.py
.venv/bin/python experiments/scripts/build_judge_sft_dataset.py
```

The builders create conversation-level train/validation/test splits to avoid leakage.

## Convert To MLX Dataset Format

MLX-LM expects a directory containing `train.jsonl`, `valid.jsonl`, and `test.jsonl`.

```bash
.venv/bin/python experiments/scripts/build_mlx_sft_dataset.py \
  --config experiments/configs/qwen2.5_7b_agent_lora.yaml

.venv/bin/python experiments/scripts/build_mlx_sft_dataset.py \
  --config experiments/configs/qwen2.5_7b_judge_lora.yaml
```

## Train Locally With MLX

Dry-run first:

```bash
.venv/bin/python experiments/scripts/train_qwen25_mlx_lora.py \
  --config experiments/configs/qwen2.5_7b_agent_lora.yaml \
  --dry-run

.venv/bin/python experiments/scripts/train_qwen25_mlx_lora.py \
  --config experiments/configs/qwen2.5_7b_judge_lora.yaml \
  --dry-run
```

Train:

```bash
.venv/bin/python experiments/scripts/train_qwen25_mlx_lora.py \
  --config experiments/configs/qwen2.5_7b_agent_lora.yaml

.venv/bin/python experiments/scripts/train_qwen25_mlx_lora.py \
  --config experiments/configs/qwen2.5_7b_judge_lora.yaml
```

The default configs validate every `50` training iterations and score `150` validation batches per evaluation.

## Evaluate

Baseline must be the pinned Ollama base model. After creating the Ollama model artifacts below:

```bash
.venv/bin/python experiments/scripts/evaluate_agent_qwen25.py \
  --candidate-model qwen2.5-7b-agent-debt:v0.1

.venv/bin/python experiments/scripts/evaluate_judge_qwen25.py \
  --candidate-model qwen2.5-7b-judge-debt:v0.1
```

## Convert MLX Adapter To Ollama Artifact

Fuse the MLX adapter and export a GGUF:

```bash
.venv/bin/python experiments/scripts/convert_mlx_to_ollama_artifact.py \
  --config experiments/configs/qwen2.5_7b_agent_lora.yaml

.venv/bin/python experiments/scripts/convert_mlx_to_ollama_artifact.py \
  --config experiments/configs/qwen2.5_7b_judge_lora.yaml
```

This writes a GGUF and an Ollama `Modelfile`. To also run `ollama create`, pass `--create`:

```bash
.venv/bin/python experiments/scripts/convert_mlx_to_ollama_artifact.py \
  --config experiments/configs/qwen2.5_7b_agent_lora.yaml \
  --create
```

If disk is tight, first export F16 with MLX, then quantize the GGUF with llama.cpp to a smaller format such as `Q4_K_M`, and point the Modelfile at the quantized GGUF:

```bash
.venv/bin/python experiments/scripts/export_qwen25_to_ollama.py \
  --gguf-path /path/to/quantized.Q4_K_M.gguf \
  --ollama-name qwen2.5-7b-agent-debt:v0.1 \
  --output-dir experiments/outputs/qwen2.5-7b-agent-debt-v0.1/ollama \
  --create
```
