# Codebase Navigation

> **Legacy:** this file-by-file walk covers the Python codebase as of April 2026 and predates the 5-state Next.js revamp in [`web/`](web/README.md). It does not describe `web/`.

This document walks the repository file by file. It covers every tracked path returned by `rg --files` at the time of writing; transient cache files, local databases, and other untracked runtime byproducts are intentionally excluded.

For readable source and text artifacts, the descriptions below are based on the file contents. For binary model artifacts such as `.pt`, `.safetensors`, and `.gguf`, the descriptions are inferred from the file name, directory, and the surrounding training/export pipeline.

## Repository Root

### `README.md`

This is the main repository readme and the highest-level entry point for a new reader. It explains the runtime architecture, setup flow, localhost usage, and the current state of the experiment tracks.

### `CODEBASE_NAVIGATION.md`

This file is the detailed file-by-file navigation guide for the repository. It exists to help a reviewer understand where everything lives and what role each asset plays.

### `eval_takehome.py`

This is a standalone evaluator exercise scaffold that predates or sits adjacent to the main `src/eval/` interfaces. It defines an `AgentEvaluator` class with placeholder behavior and shows the expected evaluation I/O shape against production-style conversation logs.

### `requirements.txt`

This file pins the lightweight Python dependencies needed for the localhost app and the test suite. It does not fully capture the heavier experiment/runtime dependencies like `torch`, `fasttext`, or `mlx-lm`, so it should be treated as a base layer rather than a complete environment lockfile.

### `run_localhost.py`

This is the simplest runtime entrypoint in the repository. It boots Uvicorn against the FastAPI app defined in `src/local_runtime/web_app.py` and exposes the localhost simulator on port 8000.

## `src/`

### `src/__init__.py`

This file marks `src` as a Python package. It contains no runtime logic and mainly enables package-style imports across the repository.

## `src/actions/`

### `src/actions/__init__.py`

This file marks the `actions` directory as a package. It does not export additional helpers or behavior on its own.

### `src/actions/action_engine.py`

This module maps state transitions to operational action requests such as settlement quoting, payment confirmation, and escalation. It also contains guardrail validation around settlement amounts and action legality for a given transition.

### `src/actions/action_models.py`

This file defines the typed action contracts used by the orchestrator and action layer. It includes the `ActionType` enum plus dataclasses for action requests and action execution results.

### `src/actions/executors.py`

This module is an interface boundary for action execution logic. It is currently scaffolding-only, which signals that side-effecting integrations were intentionally separated from the deterministic transition mapping.

## `src/analytics/`

### `src/analytics/__init__.py`

This file marks the analytics directory as a package. It does not currently contain shared exports or bootstrap logic.

### `src/analytics/dashboard_exports.py`

This module defines a contract for exporting dashboard-ready analytics views. It is not implemented yet, so it currently documents an intended extension point rather than active behavior.

### `src/analytics/metrics_service.py`

This file declares the metrics service interface for conversation analytics and monitoring. It is a placeholder contract that suggests a future layer for aggregations, trend metrics, or reporting endpoints.

## `src/api/`

### `src/api/__init__.py`

This file marks the API directory as a package. It does not currently add behavior beyond enabling imports.

### `src/api/dto.py`

This module defines transport-level DTOs for webhook-style borrower messages and system events. It standardizes the payload shape expected by any future production controller layer.

### `src/api/webhook_controller.py`

This file defines the abstract webhook-controller boundary between external transports and the orchestrator. It is intentionally unimplemented, which makes it clear that the localhost simulator is the active runtime while production ingress remains a planned layer.

## `src/compliance/`

### `src/compliance/__init__.py`

This file marks the compliance directory as a package. It does not contain package-level initialization logic.

### `src/compliance/compliance_engine.py`

This is the central compliance decision module in the runtime. It combines deterministic rule hits, semantic similarity scoring, and LLM adjudication into a single escalation/no-escalation decision with reason flags.

### `src/compliance/embedding_layer.py`

This module handles semantic compliance screening via embeddings and stored reviewed examples. It computes the strongest similarity per compliance category and acts as the bridge between raw embeddings and compliance policy.

### `src/compliance/llm_judge.py`

This file contains the compliance judge that resolves ambiguous semantic cases using a local Qwen/Ollama model. It expects JSON output and reduces the result to a controlled verdict plus rationale.

### `src/compliance/rule_layer.py`

This module implements the deterministic phrase-matching layer for high-risk borrower statements. It catches explicit DNC, legal threats, abusive language, and hardship triggers before any softer semantic model is needed.

## `src/config/`

### `src/config/__init__.py`

This file marks the config directory as a package. It has no runtime logic of its own.

### `src/config/config_loader.py`

This file defines the configuration loading contract for environment and YAML sources. It is still a stub, so it documents the intended shape of configuration management rather than a working implementation.

### `src/config/config_models.py`

This module contains the dataclasses for app-level configuration, including compliance thresholds and timing rules. It is simple but important because it establishes the domain vocabulary for future config loading.

## `src/domain/`

### `src/domain/__init__.py`

This file marks the domain directory as a package. It exists primarily for import organization.

### `src/domain/models.py`

This is one of the core contract files in the repository. It defines the normalized dataclasses used across orchestration, policy, compliance, memory, and response generation.

## `src/eval/`

### `src/eval/__init__.py`

This file marks the evaluation directory as a package. It does not add package-level behavior.

### `src/eval/agent_evaluator.py`

This module declares the top-level evaluator interface for conversation-level offline or online assessment. It is unimplemented, so it currently acts as architectural scaffolding rather than a live evaluator.

### `src/eval/compliance_checker.py`

This file defines the contract for compliance-specific evaluation logic over completed conversations. It is intentionally left abstract, which mirrors the fact that the runtime has compliance detection but not yet a finished post-hoc evaluator.

### `src/eval/microstate_checker.py`

This module defines interfaces for validating micro-state quality or consistency in evaluation runs. It is still placeholder-only, which suggests that micro-state evaluation was planned but not fully productized.

### `src/eval/quality_scorer.py`

This file declares the interface for computing a normalized conversation quality score. It does not yet contain scoring heuristics or model logic.

### `src/eval/report_models.py`

This module contains the lightweight report dataclasses used by the evaluation layer. It defines a `Violation` record and an `EvaluationReport` aggregate structure.

### `src/eval/risk_scorer.py`

This file declares the contract for turning evaluator findings into a risk score. It is another placeholder interface that outlines the intended downstream monitoring API.

### `src/eval/spec_checker.py`

This module defines the spec-conformance evaluator boundary for transitions, actions, timing, and amount rules. It mirrors the runtime's hard-state design, but leaves the actual evaluator implementation for later.

## `src/integrations/`

### `src/integrations/__init__.py`

This file marks the integrations directory as a package. It does not provide shared helpers or wiring.

### `src/integrations/crm_client.py`

This module defines the CRM client contract and the borrower profile dataclass used to initialize account context. It is interface-only, which shows that the local demo profile store currently stands in for a real CRM.

### `src/integrations/ollama_client.py`

This is the concrete local-model integration layer used throughout the runtime. It wraps Ollama's chat and embedding endpoints, defines the default Qwen model names, and centralizes the system prompts used for the agent and judge.

### `src/integrations/payment_client.py`

This file defines the payment-system integration contract and the `PaymentRecord` shape. It is not implemented, but it makes clear how future payment events would be linked back into conversation state.

### `src/integrations/whatsapp_client.py`

This module defines the outbound WhatsApp transport boundary. It is just an interface today, which matches the repo's current focus on localhost simulation rather than live transport delivery.

### `src/integrations/zcm_client.py`

This file defines the settlement-approval and escalation integration contract for the ZCM system. It introduces the `SettlementQuote` type and the methods the orchestrator-side action layer would eventually call.

## `src/learning/`

### `src/learning/__init__.py`

This file marks the learning directory as a package. It does not yet export active training utilities.

### `src/learning/policy_dataset_builder.py`

This module is a stub for building policy-learning datasets. Its presence suggests a future bridge from logged orchestrator decisions to offline policy optimization work.

### `src/learning/reward_model.py`

This file defines the reward-model interface for learning-oriented experimentation. It is currently only an architectural placeholder.

### `src/learning/rl_trainer.py`

This module outlines an RL training interface for policy improvement. It is unimplemented, which is consistent with the repo's current emphasis on supervised and prompt-based experimentation rather than online reinforcement learning.

## `src/local_runtime/`

### `src/local_runtime/__init__.py`

This file marks the local runtime directory as a package. It has no runtime behavior of its own.

### `src/local_runtime/demo_profiles.py`

This module seeds the localhost simulator with realistic borrower/account profiles and persists them in SQLite. It is the main reason the local demo feels grounded, because it provides DPD, POS, TOS, settlement floor, language, and verification metadata.

### `src/local_runtime/models.py`

This file defines the Pydantic request and response models for the localhost FastAPI endpoints. It keeps the simulator API strict and self-documenting without mixing schema logic into the route handlers.

### `src/local_runtime/orchestrator_runtime.py`

This is the composition root for the local demo app. It wires together SQLite stores, compliance seeding, model registry seeding, demo profiles, and the real conversation orchestrator so the UI exercises the actual pipeline.

### `src/local_runtime/ui/app.js`

This is the front-end controller for the localhost simulator UI. It handles chat submission, state refreshes, tab updates, and rendering of execution flow, traces, metrics, and model metadata.

### `src/local_runtime/ui/index.html`

This file defines the structure of the localhost simulator page. It lays out the chat view and the observability-oriented panels that make the backend easier to inspect during development.

### `src/local_runtime/ui/styles.css`

This stylesheet controls the look and layout of the localhost simulator. It is responsible for turning a functional debug page into a usable local inspection surface.

### `src/local_runtime/web_app.py`

This module defines the FastAPI application used by `run_localhost.py`. It exposes health, conversation listing, state snapshot, chat, and reset endpoints over the orchestrator-backed local runtime.

## `src/memory/`

### `src/memory/__init__.py`

This file marks the memory directory as a package. It has no package-level behavior or exports.

### `src/memory/conversation_store.py`

This module defines the abstract interface for storing and retrieving normalized conversation turns. It is useful because the orchestrator depends on a store contract rather than being tied directly to SQLite.

### `src/memory/event_log_store.py`

This file declares the audit-event logging interface used by the orchestrator. It captures the idea that classifications, compliance decisions, actions, and transitions should all be persisted as immutable events.

### `src/memory/models.py`

This module contains the persistence-layer dataclasses for audit events, trace steps, execution traces, and model updates. These types are separate from the domain models because they describe operational observability rather than borrower-facing business state.

### `src/memory/sqlite_connection.py`

This file centralizes SQLite connection creation and schema initialization. It ensures the database path exists, turns on foreign keys, applies the schema bootstrap, and standardizes the row factory.

### `src/memory/sqlite_conversation_store.py`

This module provides the concrete SQLite implementation of the conversation-turn store. It appends normalized turns, supports recent-window reads, and retrieves full conversation histories for evaluation or UI snapshots.

### `src/memory/sqlite_event_log_store.py`

This file is the concrete SQLite-backed audit log implementation. It turns orchestrator decisions into immutable event rows that can later support debugging, analytics, or offline dataset generation.

### `src/memory/sqlite_model_registry.py`

This module stores the active version for each model component and also appends a change log over time. It is a small but useful observability layer because it lets the UI expose what models were active during a run.

### `src/memory/sqlite_schema.py`

This file contains the full SQL schema for the local durable runtime. It defines tables for state, turns, audit events, traces, model registry entries, compliance examples, and demo borrower profiles, plus a small migration list.

### `src/memory/sqlite_serialization.py`

This module handles JSON and dataclass serialization for the SQLite stores. It is the glue that converts between Python domain objects, persisted JSON payloads, and reconstructed rows.

### `src/memory/sqlite_state_store.py`

This file provides the SQLite implementation of the conversation state store. It persists the current spec state, execution state, and probabilistic micro-state snapshot for each conversation.

### `src/memory/sqlite_trace_store.py`

This module stores turn-level execution traces and the ordered steps inside each trace. It is what makes the localhost observability views able to show the internal pipeline stage by stage.

### `src/memory/sqlite_vector_store.py`

This file persists reviewed compliance examples and computes local similarity scores against them. It supports both dense embedding cosine similarity and a token-based fallback when embeddings are not available.

### `src/memory/state_store.py`

This module defines the abstract interface for persisting current conversation state. It deliberately separates state mutation from the higher-level orchestrator logic.

### `src/memory/vector_store.py`

This file declares the interface for compliance-example storage and similarity lookup. It is the abstraction that allows the embedding compliance layer to remain storage-agnostic.

## `src/nlp/`

### `src/nlp/__init__.py`

This file marks the NLP directory as a package. It does not contain package bootstrapping or shared exports.

### `src/nlp/bilstm_classifier.py`

This module contains the production inference implementation for the borrower intent BiLSTM. It loads the tokenizer, label map, config, and PyTorch checkpoint from experiment artifacts and performs sliding-window CPU inference.

### `src/nlp/classification_engine.py`

This file wraps the BiLSTM classifier behind the orchestrator's `ClassificationResult` contract. It also handles label-confidence normalization and constructs the full conversation window seen by the model.

### `src/nlp/embedding_client.py`

This module defines the minimal protocol expected of any embedding provider. It keeps the semantic compliance code decoupled from the Ollama-specific adapter.

### `src/nlp/json_output.py`

This file contains a small but important helper for parsing JSON-only LLM outputs. It strips code fences, searches for embedded objects when needed, and enforces that the result is a JSON object.

### `src/nlp/language_detector.py`

This module uses a local LLM to infer the borrower's preferred response language when metadata does not already specify it. It narrows the output to a controlled set of languages relevant to the repo's multilingual debt-collection use case.

### `src/nlp/llm_client.py`

This file defines the protocol for LLM-backed generation clients. It standardizes both raw `generate()` and chat-style `chat()` methods so the runtime components can stay implementation-agnostic.

### `src/nlp/micro_state_engine.py`

This module performs probabilistic micro-state inference by prompting a Qwen/Ollama model for JSON distributions. It then smooths those distributions against prior state using the belief updater in `src/state/micro_states.py`.

### `src/nlp/prompt_builder.py`

This file builds structured prompts for response generation and reserves placeholder methods for future classification and micro-state prompt construction. It is also where the strategy-specific generation instructions and global style/compliance rules are centralized.

### `src/nlp/response_generator.py`

This module generates borrower-facing text and contains the response compliance reviewer. It can detect issues like missing escalation handoff or unsafe amount disclosure before verification, and then request a repaired response from the model.

## `src/orchestrator/`

### `src/orchestrator/__init__.py`

This file marks the orchestrator directory as a package. It does not provide extra exports.

### `src/orchestrator/conversation_orchestrator.py`

This is the core runtime engine of the repository. It coordinates every turn-level step from state loading and classification through micro-state inference, compliance, policy, actions, response generation, persistence, and trace logging.

## `src/policy/`

### `src/policy/__init__.py`

This file marks the policy directory as a package. It contains no package-level logic.

### `src/policy/policy_engine.py`

This module selects the message strategy and candidate next state based on spec state, borrower classification, and probabilistic micro-state thresholds. It is the main decision layer that translates raw signals into negotiation behavior while staying inside hard-state constraints.

### `src/policy/strategy_catalog.py`

This file defines the finite set of named message strategies used by the policy and prompt layers. It gives the rest of the system a controlled taxonomy like `verify_identity`, `full_payment_request`, `hardship_settlement`, and `escalation_handoff`.

## `src/state/`

### `src/state/__init__.py`

This file marks the state directory as a package. It does not contain shared helpers.

### `src/state/amount_rules.py`

This module implements deterministic account and settlement amount guardrails. It raises a specialized `AmountValidationError` that preserves both a technical failure reason and a borrower-safe fallback message.

### `src/state/execution_states.py`

This file defines the orchestrator's internal execution-state enum. These states are not borrower-facing; they exist to track where the pipeline is mid-turn and to support retry handling.

### `src/state/micro_states.py`

This is the probabilistic belief-state model for negotiation posture. It defines distributions, projection logic, entropy/confidence metadata, and helper semantics like settlement readiness, escalation risk, and empathy need.

### `src/state/spec_states.py`

This module defines the hard conversation state machine and related enums for borrower classification, confidence, and system event types. It is the main source of truth for which transitions are legal and which states are terminal.

### `src/state/timing_rules.py`

This file contains quiet-hours, follow-up spacing, and dormancy rules. It is purely deterministic and represents the operational timing guardrail layer around the conversation flow.

### `src/state/transition_rules.py`

This module maps borrower and system signals to candidate next states before policy or compliance overrides are applied. It embeds the one special backward-transition exception and keeps the transition semantics explicit.

## `tests/`

### `tests/test_block1_deterministic_engine.py`

This test file validates the deterministic foundations of the system, including state-machine transitions, timing rules, amount validation, and action mapping. It acts like a guardrail suite for the non-LLM business logic.

### `tests/test_block2_persistence_audit.py`

This file tests the persistence and audit-store behavior. It ensures the SQLite-backed memory layer correctly records state, turns, events, traces, and other operational data structures.

### `tests/test_block3_compliance_layer.py`

This module tests the layered compliance system. It verifies deterministic rule hits, semantic scoring behavior, and escalation outcomes for compliance-sensitive borrower inputs.

### `tests/test_block4_policy_engine.py`

This file exercises the policy engine's threshold-driven decision logic. It validates how state, classification, and micro-state probabilities combine into concrete strategy and next-state choices.

### `tests/test_block5_nlp_inference.py`

This test file covers the NLP helper layer, including classification wiring, language detection, conversation-window formatting, and micro-state inference smoothing behavior. It is especially useful for understanding what the repository expects from model-adjacent components without having to run live Ollama calls.

### `tests/test_block7_orchestrator.py`

This module tests the top-level conversation orchestrator in integration style using fake dependencies. It confirms that the orchestrator persists turns, applies compliance overrides, handles system events, and sets retry state on failures.

### `tests/test_ollama_client.py`

This file validates the local Ollama adapter behavior. It focuses on request/response handling and the contract the rest of the runtime expects from the generation and embedding clients.

### `tests/test_probabilistic_micro_states.py`

This module tests the math and helper semantics of the probabilistic micro-state layer. It is useful for confirming that the belief distributions, projections, and smoothing metadata behave the way the policy engine assumes.

### `tests/test_response_compliance_regeneration.py`

This file tests the response generation repair loop. It verifies that harmless responses pass through unchanged while unsafe patterns trigger a second-pass regeneration.

## `experiments/`

### `experiments/README.md`

This is the top-level experiments readme. It explains the purpose of the experiments directory and points to the three major experiment tracks currently present in the repo.

### `experiments/bilstm_intent/README.md`

This document is the design and execution note for the supervised borrower-intent classifier experiment. It spells out the dataset structure, architecture, evaluation goals, acceptance thresholds, and promotion plan into the runtime.

### `experiments/fine_tuning/README.md`

This readme explains the Qwen2.5 7B fine-tuning workflow. It covers SFT dataset building, MLX-format conversion, local LoRA training, evaluation scripts, and Ollama export steps.

## `experiments/configs/`

### `experiments/configs/qwen2.5_7b_agent_lora.yaml`

This YAML file is the configuration for the agent-side Qwen2.5 LoRA run. It specifies the pinned base model, dataset paths, MLX training hyperparameters, and the output locations for adapters, merged weights, and Ollama exports.

### `experiments/configs/qwen2.5_7b_judge_lora.yaml`

This YAML file is the configuration for the judge-side Qwen2.5 LoRA run. It is structurally similar to the agent config, but points at judge datasets, judge outputs, and slightly different training metadata like the seed and evaluation batch count.

## `experiments/datasets/`

### `experiments/datasets/README.md`

This readme explains the curated datasets used by the experiments. It covers the micro-state threshold corpus, the compliance projection-head seed data, and the borrower-intent BiLSTM seed dataset.

### `experiments/datasets/borrower_intent_bilstm_seed.jsonl`

This JSONL file is the main training corpus for the BiLSTM borrower-intent classifier. It contains sliding conversation windows, labels, language/source metadata, and a mix of production-derived weak labels plus manually crafted examples.

### `experiments/datasets/compliance_projection_head_dataset.jsonl`

This dataset contains labeled text rows for the compliance projection-head experiment. It appears to be a compact, class-balanced seed corpus across `dnc`, `legal_threat`, `abuse`, `severe_hardship`, and `none`.

### `experiments/datasets/micro_state_threshold_dataset.jsonl`

This JSONL dataset stores curated six-turn conversations for threshold-oriented micro-state scoring. Each row encodes the target parameter, ground truth, language, signal turns, and a flattened text rendering for the scoring scripts.

### `experiments/datasets/mlx_agent/train.jsonl`

This file is the MLX-LM training split for the fine-tuned agent model. It is a format-converted derivative of the larger agent SFT dataset and is shaped specifically for MLX LoRA training.

### `experiments/datasets/mlx_agent/valid.jsonl`

This file is the MLX-LM validation split for the agent fine-tuning experiment. It provides the held-out rows used during periodic MLX evaluation checkpoints.

### `experiments/datasets/mlx_agent/test.jsonl`

This file is the MLX-LM test split for the agent fine-tuning experiment. It supports final evaluation of the candidate agent adapter after training/export.

### `experiments/datasets/mlx_judge/train.jsonl`

This file is the MLX-LM training split for the fine-tuned judge model. It is the judge counterpart to the agent MLX data directory.

### `experiments/datasets/mlx_judge/valid.jsonl`

This file is the MLX-LM validation split for the judge fine-tuning experiment. It is used for checkpoint-time evaluation during judge LoRA training.

### `experiments/datasets/mlx_judge/test.jsonl`

This file is the MLX-LM test split for the judge fine-tuning experiment. It supports post-training evaluation of the candidate judge model.

### `experiments/datasets/qwen25_agent_sft_train.jsonl`

This file is the raw supervised fine-tuning training split for the Qwen agent experiment. It stores multi-task prompt/response rows before they are converted into MLX's directory-based format.

### `experiments/datasets/qwen25_agent_sft_val.jsonl`

This file is the raw validation split for the Qwen agent SFT dataset. It is used by the evaluation and conversion scripts to keep holdout data separate from training.

### `experiments/datasets/qwen25_agent_sft_test.jsonl`

This file is the raw test split for the Qwen agent SFT dataset. It underpins the held-out comparison between the pinned base model and the fine-tuned candidate model.

### `experiments/datasets/qwen25_judge_sft_train.jsonl`

This file is the raw training split for the Qwen judge SFT dataset. It contains the structured judge tasks used to teach the model to output compliance and evaluation judgments.

### `experiments/datasets/qwen25_judge_sft_val.jsonl`

This file is the raw validation split for the judge SFT dataset. It is used to monitor judge training quality without contaminating the final held-out test set.

### `experiments/datasets/qwen25_judge_sft_test.jsonl`

This file is the raw held-out test split for the Qwen judge experiment. It supports exact-match style evaluation of JSON validity, verdict accuracy, and escalation agreement.

## `experiments/scripts/`

### `experiments/scripts/build_agent_sft_dataset.py`

This script builds the raw supervised fine-tuning dataset for the agent-side Qwen experiment. It likely transforms production logs and related annotations into prompt/response rows matching the tasks used by the runtime.

### `experiments/scripts/build_judge_sft_dataset.py`

This script builds the judge-side supervised fine-tuning dataset. It exists to turn evaluation/compliance-style examples into a consistent JSON-centered training format for the judge model.

### `experiments/scripts/build_mlx_sft_dataset.py`

This module converts raw SFT JSONL splits into the directory layout expected by MLX-LM. It is a formatting bridge rather than a modeling script.

### `experiments/scripts/convert_mlx_to_ollama_artifact.py`

This script fuses MLX adapters into exportable model artifacts and prepares Ollama-compatible output files. It is the main post-training bridge from MLX checkpoints to a locally servable model.

### `experiments/scripts/evaluate_agent_qwen25.py`

This module evaluates a candidate fine-tuned agent model against the pinned Qwen2.5 base using held-out SFT tasks. It focuses on JSON validity and task-label agreement rather than free-form subjective scoring.

### `experiments/scripts/evaluate_judge_qwen25.py`

This script evaluates a candidate judge model against the pinned base on held-out judge tasks. It measures JSON validity, verdict agreement, and `requires_escalation` agreement.

### `experiments/scripts/export_qwen25_to_ollama.py`

This file prepares an Ollama export around an already produced GGUF file. It exists so a quantized model can still be wrapped in a proper `Modelfile` and optionally registered with Ollama.

### `experiments/scripts/projection_head.py`

This module contains the actual projection-head model and its training utilities for the compliance experiment. It is the core algorithmic implementation behind `train_compliance_projection_head.py`.

### `experiments/scripts/qwen25_experiment_common.py`

This file centralizes shared helpers for the Qwen2.5 experiment scripts. It handles things like config loading, JSONL utilities, registry validation, and pinned-model consistency checks.

### `experiments/scripts/rebuild_bilstm_conv_window.py`

This script regenerates the sliding-window borrower-intent dataset from source logs and seeds. It is useful when the corpus-building logic changes or fresh production logs need to be ingested.

### `experiments/scripts/score_llm_intent_baseline.py`

This module scores the current LLM-based borrower-intent baseline against the same data used for the BiLSTM experiment. It exists to make the BiLSTM comparison explicit rather than relying on intuition.

### `experiments/scripts/score_micro_state_threshold_dataset.py`

This script prompts a local model to assign continuous scores to the micro-state threshold dataset. It also includes resumable-output behavior so long scoring jobs can append results safely and restart from partial progress.

### `experiments/scripts/train_bilstm_intent_classifier.py`

This is the full training and evaluation script for the BiLSTM borrower-intent model. It handles dataset loading, vocabulary construction, optional FastText initialization, train/val/test evaluation, latency measurement, and artifact export.

### `experiments/scripts/train_compliance_projection_head.py`

This script trains and evaluates the compliance projection-head experiment. It performs a stratified split, fits the head, computes representation metrics, and writes both the learned artifact and validation report.

### `experiments/scripts/train_qwen25_lora.py`

This module is the non-MLX LoRA training path for Qwen2.5. It exists for CUDA/Hugging Face style training even though the repo now recommends the MLX workflow for local Apple Silicon use.

### `experiments/scripts/train_qwen25_mlx_lora.py`

This script is the main local LoRA training wrapper for Qwen2.5 on MLX-LM. It validates config assumptions, resolves resume checkpoints, and constructs the actual MLX training command.

### `experiments/scripts/validate_bilstm_intent_dataset.py`

This module validates the borrower-intent dataset shape and consistency before training. It helps catch malformed rows, label mismatches, or conversation-window issues early.

## `experiments/outputs/` - BiLSTM Final Run

### `experiments/outputs/bilstm_intent/config.json`

This JSON file stores the exported training configuration for the final BiLSTM run. The runtime classifier depends on it to reconstruct inference assumptions like tokenization and spec-state inclusion.

### `experiments/outputs/bilstm_intent/label_map.json`

This file maps numeric class ids to borrower-intent labels and back. It is essential for decoding model logits into runtime-safe classification labels.

### `experiments/outputs/bilstm_intent/tokenizer.json`

This JSON file stores the final vocabulary/tokenizer metadata for the BiLSTM run. It ensures inference uses the same token ids that were seen during training.

### `experiments/outputs/bilstm_intent/model.pt`

This is the promoted final PyTorch checkpoint for the borrower-intent classifier. The production `ClassificationEngine` reads from this artifact directory by default.

### `experiments/outputs/bilstm_intent/model_epoch_10.pt`

This checkpoint stores the model state after epoch 10 of the full BiLSTM run. It exists for inspection, rollback, or early-stopping analysis across training history.

### `experiments/outputs/bilstm_intent/model_epoch_20.pt`

This checkpoint stores the model state after epoch 20. It is one of the intermediate saved snapshots used to preserve training progress and compare model quality over time.

### `experiments/outputs/bilstm_intent/model_epoch_30.pt`

This checkpoint stores the model state after epoch 30. It is notable because the runtime classifier currently defaults to this checkpoint name when constructing the BiLSTM inference model.

### `experiments/outputs/bilstm_intent/model_epoch_40.pt`

This checkpoint stores the model state after epoch 40. Like the other epoch snapshots, it gives the training run a recoverable and inspectable history.

### `experiments/outputs/bilstm_intent/model_epoch_50.pt`

This checkpoint stores the model state after epoch 50. It belongs to the same saved-series strategy used for the final run.

### `experiments/outputs/bilstm_intent/model_epoch_60.pt`

This checkpoint stores the model state after epoch 60. It is part of the long-run training trail kept under the final BiLSTM output directory.

### `experiments/outputs/bilstm_intent/model_epoch_70.pt`

This checkpoint stores the model state after epoch 70. It helps make the training run reproducible and analyzable at multiple stopping points.

### `experiments/outputs/bilstm_intent/model_epoch_80.pt`

This checkpoint stores the model state after epoch 80. It is another intermediate recovery point from the full training process.

### `experiments/outputs/bilstm_intent/model_epoch_90.pt`

This checkpoint stores the model state after epoch 90. It continues the epoch-by-epoch archive of the trained BiLSTM.

### `experiments/outputs/bilstm_intent/model_epoch_100.pt`

This checkpoint stores the model state after epoch 100. It is useful if one wants to compare later-epoch overfitting or underfitting behavior against the promoted final model.

### `experiments/outputs/bilstm_intent/model_epoch_110.pt`

This checkpoint stores the model state after epoch 110. It is another preserved snapshot from the long-horizon final training run.

### `experiments/outputs/bilstm_intent/model_epoch_120.pt`

This checkpoint stores the model state after epoch 120. It exists for resume safety and training-curve analysis.

### `experiments/outputs/bilstm_intent/model_epoch_130.pt`

This checkpoint stores the model state after epoch 130. It is one of the latest intermediate snapshots before the final saved state.

### `experiments/outputs/bilstm_intent/model_epoch_140.pt`

This checkpoint stores the model state after epoch 140. It appears to be the final epoch-specific snapshot retained alongside the promoted model file.

### `experiments/outputs/bilstm_intent/bilstm_intent_metrics.json`

This JSON file contains the full quantitative summary of the final BiLSTM experiment. It includes baselines, training history, validation/test metrics, confusion matrices, and latency measurements.

### `experiments/outputs/bilstm_intent/bilstm_intent_confusion_matrix.json`

This file isolates the confusion-matrix output for the final BiLSTM run. It is useful for label-level error analysis without opening the larger metrics bundle.

### `experiments/outputs/bilstm_intent/bilstm_intent_predictions.jsonl`

This JSONL file stores row-level predictions from the final BiLSTM run. It enables detailed review of per-example behavior, confidence, and disagreements.

### `experiments/outputs/bilstm_intent/bilstm_intent_errors.jsonl`

This file contains the model's misclassified examples for focused error analysis. It is especially valuable for reviewing high-confidence failures and escalation-label misses.

## `experiments/outputs/` - BiLSTM Smoke Run

### `experiments/outputs/bilstm_intent_smoke/config.json`

This JSON file stores the exported configuration for the smoke BiLSTM run. It documents the smaller or faster experiment settings used for the proof-of-concept pass.

### `experiments/outputs/bilstm_intent_smoke/label_map.json`

This file maps class ids to labels for the smoke run. It mirrors the final-run label map but is tied to the smoke experiment artifacts.

### `experiments/outputs/bilstm_intent_smoke/tokenizer.json`

This JSON file stores the smoke-run tokenizer and vocabulary. It exists so the smoke checkpoint can be loaded consistently if needed.

### `experiments/outputs/bilstm_intent_smoke/model.pt`

This is the promoted checkpoint for the smoke run. It is not the production default, but it preserves the early experiment state as a self-contained model package.

### `experiments/outputs/bilstm_intent_smoke/bilstm_intent_metrics.json`

This metrics file records the smoke run's baselines, training curve, latency, and held-out performance. It is the clearest artifact for understanding how the concept performed before the full-scale final run.

### `experiments/outputs/bilstm_intent_smoke/bilstm_intent_confusion_matrix.json`

This file isolates the smoke run confusion matrix. It supports quick inspection of which labels were already working and which still needed improvement.

### `experiments/outputs/bilstm_intent_smoke/bilstm_intent_predictions.jsonl`

This JSONL file stores per-example smoke-run predictions. It supports granular comparison against later runs and against baselines.

### `experiments/outputs/bilstm_intent_smoke/bilstm_intent_errors.jsonl`

This file stores the smoke run's error examples. It helps identify where the early model was still weak, especially before scaling training or changing embeddings.

## `experiments/outputs/` - BiLSTM FastText Smoke Run

### `experiments/outputs/bilstm_intent_fasttext_smoke/config.json`

This JSON file records the configuration for the FastText-initialized smoke run. It captures the multilingual embedding setup used in that variant.

### `experiments/outputs/bilstm_intent_fasttext_smoke/label_map.json`

This file maps labels for the FastText smoke run. It is structurally similar to the other label maps but belongs specifically to this experiment variant.

### `experiments/outputs/bilstm_intent_fasttext_smoke/tokenizer.json`

This JSON file stores the tokenizer metadata for the FastText smoke run. It ensures the run can be reloaded with the exact same vocabulary mapping.

### `experiments/outputs/bilstm_intent_fasttext_smoke/model.pt`

This is the promoted checkpoint for the FastText smoke experiment. It preserves the multilingual embedding variant as a standalone inference artifact.

### `experiments/outputs/bilstm_intent_fasttext_smoke/bilstm_intent_metrics.json`

This metrics file contains the quantitative results for the FastText smoke run. It is useful for understanding the tradeoff between improved classification quality and higher inference latency compared with the random-embedding smoke run.

### `experiments/outputs/bilstm_intent_fasttext_smoke/bilstm_intent_confusion_matrix.json`

This file isolates the confusion matrix for the FastText smoke run. It makes class-level improvements and regressions easier to inspect without the rest of the metrics payload.

### `experiments/outputs/bilstm_intent_fasttext_smoke/bilstm_intent_predictions.jsonl`

This JSONL file contains row-level predictions from the FastText smoke run. It supports side-by-side comparison against the smoke baseline and the final full run.

### `experiments/outputs/bilstm_intent_fasttext_smoke/bilstm_intent_errors.jsonl`

This file stores the FastText smoke run's error examples. It is the artifact to inspect when studying what multilingual embedding initialization helped or failed to help.

## `experiments/outputs/` - Compliance And Micro-State

### `experiments/outputs/compliance_projection_head.json`

This is the learned projection-head artifact for semantic compliance screening. It likely contains the trained weight matrix, class prototypes, and config metadata needed to reuse the head.

### `experiments/outputs/compliance_projection_head_metrics.json`

This JSON file contains the training and validation metrics for the compliance projection-head experiment. It includes per-epoch representation metrics plus final validation accuracy, macro F1, and per-label scores.

### `experiments/outputs/micro_state_threshold_scores_qwen3.5-4b-q8_0.jsonl`

This JSONL file stores raw conversation-level scores assigned by a local model to the micro-state threshold dataset. It is the experiment output used to judge how well fixed policy thresholds align with model-scored evidence.

## `experiments/outputs/` - Fine-Tuned Agent Model

### `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/merged/README.md`

This file is the lightweight metadata readme emitted with the merged fine-tuned agent model. It mostly mirrors model-card-style base-model and license information rather than documenting the experiment itself.

### `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/merged/chat_template.jinja`

This template defines the chat formatting expected by the merged fine-tuned agent model. It is important because the served model needs the same prompt framing conventions it was trained or exported with.

### `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/merged/config.json`

This JSON file stores the Hugging Face-style model configuration for the merged fine-tuned agent model. It describes the architecture and runtime settings needed to load the merged weights.

### `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/merged/model.safetensors.index.json`

This file is the shard index for the merged agent weights. It maps tensor names to the multi-part `.safetensors` files that hold the full model.

### `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/merged/model-00001-of-00003.safetensors`

This is the first shard of the merged fine-tuned agent model weights. It is a binary tensor artifact and is not intended for manual inspection.

### `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/merged/model-00002-of-00003.safetensors`

This is the second shard of the merged fine-tuned agent model weights. Together with the other shards and index file, it reconstructs the exported model.

### `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/merged/model-00003-of-00003.safetensors`

This is the third shard of the merged fine-tuned agent model weights. It completes the multi-part binary export for the agent model.

### `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/merged/model.safetensors`

This file is the monolithic merged agent weight file. It provides a single-file alternative to the sharded representation for loading or export tooling.

### `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/merged/tokenizer.json`

This JSON file stores the tokenizer used by the merged agent model. It is necessary for consistent prompt tokenization during inference.

### `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/merged/tokenizer_config.json`

This file stores tokenizer configuration metadata for the merged agent model. It complements `tokenizer.json` with loading-time and formatting settings.

### `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/mlx_adapters/adapter_config.json`

This JSON file stores the MLX LoRA adapter configuration for the agent run. It documents the adapter architecture and makes the checkpoint set loadable by MLX tooling.

### `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/mlx_adapters/adapters.safetensors`

This file is the main MLX LoRA adapter weight file for the agent experiment. It represents the learned delta rather than a fully merged base model.

### `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/mlx_adapters/0000100_adapters.safetensors`

This is the saved adapter checkpoint at iteration 100 for the agent MLX run. It exists so training can be resumed or intermediate checkpoints can be compared.

### `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/mlx_adapters/0000200_adapters.safetensors`

This is the saved adapter checkpoint at iteration 200 for the agent MLX run. It is part of the same resumable training history.

### `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/mlx_adapters/0000300_adapters.safetensors`

This is the saved adapter checkpoint at iteration 300 for the agent MLX run. It is a binary progress snapshot rather than a human-readable file.

### `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/mlx_adapters/0000400_adapters.safetensors`

This is the saved adapter checkpoint at iteration 400 for the agent MLX run. It preserves later-stage training state before the final adapter selection.

### `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/mlx_adapters/0000500_adapters.safetensors`

This is the saved adapter checkpoint at iteration 500 for the agent MLX run. It is useful for checkpoint recovery and post-hoc analysis.

### `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/mlx_adapters/0000600_adapters.safetensors`

This is the saved adapter checkpoint at iteration 600 for the agent MLX run. It appears to be the last numbered saved state from the configured training horizon.

### `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/ollama/Modelfile`

This file defines how the fine-tuned agent model should be packaged for Ollama. It points the local serving stack at the right GGUF weights and preserves any serving-time prompt metadata.

### `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/ollama/qwen2.5-7b-agent-debt-v0.1.Q8_0.gguf`

This is the quantized GGUF export of the fine-tuned agent model for Ollama. It is the deployment-oriented binary artifact rather than a training-time checkpoint.

## `experiments/outputs/` - Fine-Tuned Judge Model

### `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/merged/README.md`

This file is the lightweight metadata readme emitted with the merged fine-tuned judge model. It mostly serves as model-card-style metadata tied to the base Qwen model family.

### `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/merged/chat_template.jinja`

This template defines the chat formatting for the merged judge model. It is needed so inference requests are framed the way the exported model expects.

### `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/merged/config.json`

This JSON file stores the Hugging Face-style configuration for the merged judge model. It describes the architecture and runtime settings for loading the merged weights.

### `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/merged/model.safetensors.index.json`

This file is the shard index for the merged judge model weights. It maps tensors to the three shard files that make up the exported model.

### `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/merged/model-00001-of-00003.safetensors`

This is the first shard of the merged fine-tuned judge model weights. It is a binary artifact and is meaningful only to model-loading tools.

### `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/merged/model-00002-of-00003.safetensors`

This is the second shard of the merged fine-tuned judge model weights. It forms part of the complete multi-shard exported model.

### `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/merged/model-00003-of-00003.safetensors`

This is the third shard of the merged fine-tuned judge model weights. It completes the sharded weight export.

### `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/merged/model.safetensors`

This file is the monolithic merged judge weight file. It provides a single-file representation of the fine-tuned judge model.

### `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/merged/tokenizer.json`

This JSON file stores the tokenizer for the merged judge model. It is required so evaluation prompts and inference requests are tokenized consistently.

### `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/merged/tokenizer_config.json`

This file stores tokenizer configuration metadata for the judge model. It complements the raw tokenizer vocabulary/rules file.

### `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/mlx_adapters/adapter_config.json`

This JSON file stores the MLX adapter configuration for the judge experiment. It is the metadata layer that makes the adapter checkpoints usable by MLX tooling.

### `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/mlx_adapters/adapters.safetensors`

This file is the main LoRA adapter weight file for the judge run. It holds the fine-tuned delta on top of the pinned base model.

### `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/mlx_adapters/0000100_adapters.safetensors`

This is the saved adapter checkpoint at iteration 100 for the judge MLX run. It is an intermediate training-state artifact.

### `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/mlx_adapters/0000200_adapters.safetensors`

This is the saved adapter checkpoint at iteration 200 for the judge MLX run. It preserves progress for resume and inspection.

### `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/mlx_adapters/0000300_adapters.safetensors`

This is the saved adapter checkpoint at iteration 300 for the judge MLX run. It is part of the standard numbered checkpoint series.

### `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/mlx_adapters/0000400_adapters.safetensors`

This is the saved adapter checkpoint at iteration 400 for the judge MLX run. It captures a later training stage before the final saved iteration.

### `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/mlx_adapters/0000500_adapters.safetensors`

This is the saved adapter checkpoint at iteration 500 for the judge MLX run. It serves the same resume and comparison role as the other numbered checkpoints.

### `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/mlx_adapters/0000600_adapters.safetensors`

This is the saved adapter checkpoint at iteration 600 for the judge MLX run. It appears to be the final numbered checkpoint from the configured training schedule.

### `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/ollama/Modelfile`

This file defines how the fine-tuned judge model should be loaded by Ollama. It is the serving wrapper around the quantized GGUF export.

### `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/ollama/qwen2.5-7b-judge-debt-v0.1.Q8_0.gguf`

This is the quantized GGUF export of the fine-tuned judge model. It is the deployment-oriented binary artifact for local Ollama serving.

## `fused_model/`

### `fused_model/README.md`

This file is a small metadata readme for the fused model package checked into the repo root. It identifies the base model family and mirrors the lightweight model-card metadata used by the merged experiment outputs.

### `fused_model/chat_template.jinja`

This template defines the chat formatting for the fused model artifact. It is the prompt-framing companion to the tokenizer and weight files.

### `fused_model/config.json`

This JSON file stores the model configuration for the fused model artifact. It is used by loading tools to reconstruct the right architecture around the saved weights.

### `fused_model/model.safetensors.index.json`

This file is the shard index for the fused model weights. It maps parameter tensors to the binary safetensor file layout.

### `fused_model/model.safetensors`

This is the fused model's weight file. It is a binary artifact intended for model loading and not for manual editing or review.

### `fused_model/tokenizer.json`

This JSON file stores the tokenizer for the fused model. It is needed for consistent prompt encoding during inference.

### `fused_model/tokenizer_config.json`

This file stores additional tokenizer configuration metadata for the fused model. It complements the main tokenizer rules and vocabulary file.
