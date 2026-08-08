# WhatsApp Debt Collection Agent

> **Note:** This Python codebase is the **legacy** system. The revamped agent — a 5-state, tool-using state machine as a Next.js/TypeScript app with a local agent mode and a read-only Vercel showcase — lives in [`web/`](web/README.md).

This repository contains a locally runnable WhatsApp debt-collection agent simulator, backed by a real multi-stage orchestration pipeline and a separate experimentation track for model, policy, and compliance research.

At a high level, the system combines:

- a hard spec-state machine for legal progression guardrails,
- probabilistic borrower micro-state inference,
- layered compliance detection,
- policy-driven messaging strategy selection,
- SQLite-backed persistence, tracing, and model registry logging,
- a FastAPI localhost UI for end-to-end testing and observability.

It is best read as two connected codepaths:

1. `src/`: the runtime/orchestration system
2. `experiments/`: offline training, evaluation, and model-development work

## System Overview

```text
Borrower Message / Local UI
        |
        v
ConversationOrchestrator
        |
        +--> State Store / Conversation Store / Audit Log / Trace Store
        |
        +--> ClassificationEngine
        |      BiLSTM borrower-intent classifier
        |
        +--> MicroStateEngine
        |      Qwen/Ollama JSON inference + temporal smoothing
        |
        +--> ComplianceEngine
        |      Rule layer + embedding similarity + LLM judge
        |
        +--> PolicyEngine
        |      spec-state + thresholds + strategy selection
        |
        +--> ActionEngine
        |      transition-to-action mapping
        |
        +--> ResponseGenerator
               strategy-aware LLM response + compliance repair
        |
        v
Persisted Turn + Trace + Outbound Reply
```

## Current Status

What is implemented today:

- end-to-end borrower-message orchestration through classification, micro-state inference, compliance, policy, action selection, and response generation
- durable SQLite storage for state, turns, audit events, traces, model versions, and demo borrower profiles
- a localhost chat + observability UI with a conversation sidebar, searchable history, and new-chat creation
- seeded borrower profiles plus synthetic profile generation for arbitrary new conversation IDs
- a production-wired BiLSTM borrower intent classifier loaded from checked-in epoch-150 artifacts
- policy routing for graceful close / dormant handling when a borrower disengages after agreeing to a settlement path
- experiment pipelines for BiLSTM intent training, compliance embedding projection, micro-state threshold scoring, and Qwen2.5 LoRA fine-tuning

What is still mostly contract/scaffolding:

- external transport/integration clients under `src/integrations/` such as WhatsApp, CRM, payment, and ZCM
- evaluator/analytics/learning interfaces under `src/eval/`, `src/analytics/`, and `src/learning/`
- environment/config loading under `src/config/config_loader.py`

As of this draft, the checked-in test suite passes:

- `98 passed in 1.35s`

## Evaluator Submission

This repo now includes a take-home-ready evaluator bundle:

- evaluator entrypoint: [`eval_takehome.py`](/Users/aryanpandey/Documents/codebases/WhatsApp-debt-collection-agent/eval_takehome.py)
- formal spec: [`spec.tex`](/Users/aryanpandey/Documents/codebases/WhatsApp-debt-collection-agent/spec.tex)
- actual evaluation data: [`data/conversation_agent.sqlite3`](/Users/aryanpandey/Documents/codebases/WhatsApp-debt-collection-agent/data/conversation_agent.sqlite3)
- SQLite SQL dump: [`data/conversation_agent_dump.sql`](/Users/aryanpandey/Documents/codebases/WhatsApp-debt-collection-agent/data/conversation_agent_dump.sql)
- generated violation report: [`reports/sqlite_violation_report.json`](/Users/aryanpandey/Documents/codebases/WhatsApp-debt-collection-agent/reports/sqlite_violation_report.json)
- readable report summary: [`reports/sqlite_violation_report.md`](/Users/aryanpandey/Documents/codebases/WhatsApp-debt-collection-agent/reports/sqlite_violation_report.md)
- evaluator writeup: [`docs/EVALUATOR_WRITEUP.md`](/Users/aryanpandey/Documents/codebases/WhatsApp-debt-collection-agent/docs/EVALUATOR_WRITEUP.md)
- submission guide: [`docs/SUBMISSION_REPO.md`](/Users/aryanpandey/Documents/codebases/WhatsApp-debt-collection-agent/docs/SUBMISSION_REPO.md)

Run it with:

```bash
python eval_takehome.py \
  --input data/conversation_agent.sqlite3 \
  --conversation-prefix test \
  --output reports/sqlite_violation_report.json
```

The evaluator also supports JSONL inputs such as `data/production_logs.jsonl`.
The checked-in SQL dump can be regenerated with `sqlite3 data/conversation_agent.sqlite3 .dump > data/conversation_agent_dump.sql`.
The current submission pass excludes the quiet-hours outbound rule.
It also excludes post-escalation `escalated -> escalated` handoff bookkeeping and paired post-terminal findings.
It treats `clear_response` as an accepted runtime extension to the base spec.

## Architecture

### High-Level Design

```text
Borrower Message / Local UI
        |
        v
ConversationOrchestrator
        |
        +--> State Store / Conversation Store / Audit Log / Trace Store
        |
        +--> ClassificationEngine
        |      BiLSTM borrower-intent classifier
        |
        +--> MicroStateEngine
        |      Qwen/Ollama JSON inference + temporal smoothing
        |
        +--> ComplianceEngine
        |      Rule layer + embedding similarity + LLM judge
        |
        +--> PolicyEngine
        |      spec-state + thresholds + strategy selection
        |
        +--> ActionEngine
        |      transition-to-action mapping
        |
        +--> ResponseGenerator
               strategy-aware LLM response + compliance repair
```

### Turn Lifecycle

For each inbound borrower message, the orchestrator in [`src/orchestrator/conversation_orchestrator.py`](src/orchestrator/conversation_orchestrator.py):

1. loads current spec state, execution state, recent turns, and prior micro-state
2. enforces terminal-state and verification shortcuts
3. classifies borrower intent
4. infers the borrower's probabilistic negotiation micro-state
5. runs layered compliance checks
6. selects a policy strategy and candidate next state
7. applies compliance escalation override when required
8. maps the transition to an operational action, if any
9. generates the outbound response using the last 6 persisted turns plus the current borrower message as prompt context
10. persists the turn, transition, audit events, and execution trace

## Main Components

### 1. Orchestration

- [`src/orchestrator/conversation_orchestrator.py`](src/orchestrator/conversation_orchestrator.py) is the center of the runtime.
- It creates the first outbound message for a new conversation, processes borrower turns, processes system events, and writes trace steps for each stage.
- Terminal states (`escalated`, `dormant`) bypass LLM work and return canned responses.

### 2. State Machine And Guardrails

- [`src/state/spec_states.py`](src/state/spec_states.py) defines the hard conversation states:
  `new -> message_received -> verification -> intent_asked -> settlement_explained -> amount_pending -> amount_sent -> date_amount_asked -> payment_confirmed`
  plus `escalated` and `dormant`.
- [`src/state/transition_rules.py`](src/state/transition_rules.py) maps borrower/system signals to candidate transitions.
- [`src/state/amount_rules.py`](src/state/amount_rules.py) enforces POS/TOS/floor invariants and settlement amount bounds.
- [`src/state/timing_rules.py`](src/state/timing_rules.py) contains quiet-hours, follow-up spacing, and dormancy logic.

### 3. NLP Layer

- [`src/nlp/classification_engine.py`](src/nlp/classification_engine.py) uses the checked-in BiLSTM classifier artifacts from `experiments/outputs/bilstm_intent/`, currently defaulting to `model_epoch_150.pt`.
- [`src/nlp/bilstm_classifier.py`](src/nlp/bilstm_classifier.py) performs sliding-window inference over recent interleaved agent/borrower turns.
- [`src/nlp/micro_state_engine.py`](src/nlp/micro_state_engine.py) prompts a local Ollama-hosted Qwen model to emit JSON probability distributions for ATP, WTP, trust, cooperation, urgency, and phase, with extra prompt guidance to avoid mislabeling hardship as hostility or settlement openness as refusal.
- [`src/nlp/response_generator.py`](src/nlp/response_generator.py) builds strategy-aware prompts from recent conversation context and can regenerate a draft when the response reviewer detects a compliance mismatch.
- [`src/nlp/prompt_builder.py`](src/nlp/prompt_builder.py) contains the main prompt scaffolding for response generation.

### 4. Probabilistic Borrower Micro-State

- [`src/state/micro_states.py`](src/state/micro_states.py) defines the belief-state representation.
- Each turn stores probabilities rather than a single hard label.
- The runtime tracks six dimensions on every turn: `atp`, `wtp`, `trust`, `cooperation`, `urgency`, and `phase`.
- `atp` means ability to pay. Its labels are `can_pay_full`, `can_pay_partial`, `cannot_pay`, and `unknown`.
- `can_pay_full` means the borrower appears financially able to clear the balance without needing concessions.
- `can_pay_partial` means the borrower likely has some repayment capacity but may need settlement, staging, or flexibility.
- `cannot_pay` means the borrower appears unable to make a meaningful payment right now because of hardship or cash constraints.
- `unknown` means the system does not yet have a reliable signal on repayment capacity.
- `wtp` means willingness to pay. Its labels are `willing`, `hesitant`, `refusing`, and `unknown`.
- `willing` means the borrower is dispositionally open to resolving the debt.
- `hesitant` means the borrower is not refusing outright but is uncertain, delaying, or noncommittal.
- `refusing` means the borrower is actively resistant to repayment or engagement.
- `unknown` means the borrower's intent toward payment is still unclear.
- `trust` measures how much the borrower appears to trust the agent or the process. Its labels are `high`, `medium`, and `low`.
- `high` trust supports faster movement toward commitment and concrete asks.
- `medium` trust means the borrower is still engaged but may need explanation or reassurance.
- `low` trust means the conversation likely needs trust repair before pushing harder on settlement.
- `cooperation` captures how workable the interaction is. Its labels are `cooperative`, `evasive`, and `hostile`.
- `cooperative` means the borrower is answering questions and helping the conversation progress.
- `evasive` means the borrower is deflecting, partially answering, or avoiding commitment.
- `hostile` means the borrower is adversarial, angry, or otherwise difficult to progress with safely.
- `urgency` estimates time sensitivity around resolution. Its labels are `high`, `medium`, and `low`.
- `high` urgency means the borrower appears motivated to act soon or needs fast handling.
- `medium` urgency means there is some momentum but not immediate commitment pressure.
- `low` urgency means the borrower is unlikely to act quickly without additional prompting or context.
- `phase` tracks where the borrower sits in the negotiation arc. Its labels are `discovery`, `alignment`, `negotiation`, and `commitment`.
- `discovery` means the agent is still learning the borrower's situation and constraints.
- `alignment` means both sides are converging on what type of resolution is possible.
- `negotiation` means the conversation is actively discussing numbers, concessions, or practical options.
- `commitment` means the borrower is close to or already making a concrete payment promise.
- The model keeps these as probability distributions, then optionally projects them to hard labels only when confidence and margin thresholds are strong enough.
- The policy layer then thresholds those distributions for decisions such as:
  - settlement readiness
  - refusal/escalation risk
  - hardship/empathy routing
  - trust repair
  - commitment readiness

### 5. Compliance Layer

- [`src/compliance/rule_layer.py`](src/compliance/rule_layer.py) catches deterministic DNC, legal-threat, abuse, and hardship phrases.
- [`src/compliance/embedding_layer.py`](src/compliance/embedding_layer.py) scores semantic similarity against reviewed compliance examples stored in SQLite.
- [`src/compliance/llm_judge.py`](src/compliance/llm_judge.py) adjudicates borderline cases with a Qwen judge prompt.
- [`src/compliance/compliance_engine.py`](src/compliance/compliance_engine.py) combines all three and can force immediate escalation.

### 6. Policy And Actions

- [`src/policy/policy_engine.py`](src/policy/policy_engine.py) converts state + classification + micro-state into a named strategy and candidate next state.
- Explicit settlement / closure / hardship classifications are routed through the intent policy before micro-state escalation heuristics can block them.
- `amount_pending` now has a graceful-close path that moves disengaging borrowers to `dormant` instead of looping indefinitely.
- The checked-in runtime thresholds are currently `settlement_wtp=0.25`, `refusal_wtp=0.50`, `low_trust=0.25`, `willing_commitment=0.25`, with `hardship_atp=0.45`, `hostile_cooperation=0.50`, and `high_trust=0.50` unchanged.
- Strategies are defined in [`src/policy/strategy_catalog.py`](src/policy/strategy_catalog.py).
- [`src/actions/action_engine.py`](src/actions/action_engine.py) maps state transitions to operational actions such as requesting a settlement amount, sending an approved amount, confirming payment, or escalating.

### 7. Persistence And Observability

SQLite is the default backing store for the local runtime.

- [`src/memory/sqlite_state_store.py`](src/memory/sqlite_state_store.py): current spec state, execution state, and micro-state
- [`src/memory/sqlite_conversation_store.py`](src/memory/sqlite_conversation_store.py): normalized turn history
- [`src/memory/sqlite_event_log_store.py`](src/memory/sqlite_event_log_store.py): immutable audit events
- [`src/memory/sqlite_trace_store.py`](src/memory/sqlite_trace_store.py): per-turn execution traces and trace steps
- [`src/memory/sqlite_model_registry.py`](src/memory/sqlite_model_registry.py): active component versions and model-update history
- [`src/memory/sqlite_vector_store.py`](src/memory/sqlite_vector_store.py): reviewed compliance examples and embeddings
- [`src/memory/sqlite_schema.py`](src/memory/sqlite_schema.py): schema bootstrap and migrations

### 8. Localhost Runtime

- [`src/local_runtime/orchestrator_runtime.py`](src/local_runtime/orchestrator_runtime.py) wires the real orchestrator into a local demo runtime and auto-creates a synthetic borrower profile when a new conversation ID is opened.
- [`src/local_runtime/demo_profiles.py`](src/local_runtime/demo_profiles.py) seeds four realistic borrower profiles with POS, TOS, DPD, settlement floor, language, and Aadhaar-last-4 metadata, and can generate additional synthetic profiles. Newly generated profiles currently use Aadhaar last-4 `9573`.
- [`src/local_runtime/web_app.py`](src/local_runtime/web_app.py) exposes a FastAPI app and API endpoints, including a conversation-history endpoint used by the sidebar UI.
- `run_localhost.py` launches the UI.

## Repository Layout

```text
src/
  actions/        Transition -> action mapping
  analytics/      Analytics contracts
  api/            Transport/controller contracts
  compliance/     Rule, embedding, and judge compliance layers
  config/         App config contracts
  domain/         Shared dataclasses
  eval/           Evaluation contracts
  integrations/   External service client contracts
  learning/       RL / reward-model contracts
  local_runtime/  Localhost app and seeded profiles
  memory/         SQLite stores and persistence models
  nlp/            Classification, micro-state, prompts, response generation
  orchestrator/   Top-level turn orchestration
  policy/         Policy strategies and threshold logic
  state/          Hard state machine and rule helpers

experiments/
  configs/        LoRA/MLX experiment configs
  datasets/       Labeled datasets and notes
  outputs/        Saved models, metrics, and exported artifacts
  scripts/        Training, evaluation, conversion, and scoring utilities
```

## Setup

### 1. Python Environment

### 1. Python Environment

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The checked-in `requirements.txt` is only the lightweight base layer for the local app and tests.

For the full runtime and experiments, you will also need some or all of:

- `torch` for the BiLSTM classifier and training scripts
- `fasttext-wheel` for the optional pretrained FastText intent runs
- `mlx-lm[train]` for local LoRA training on Apple Silicon
- a local `ollama` server for micro-state inference, compliance judging, and response generation

Recommended additions:

```bash
.venv/bin/python -m pip install "torch>=2.0.0"
.venv/bin/python -m pip install fasttext-wheel
.venv/bin/python -m pip install "mlx-lm[train]"
```

### 2. Local Ollama Models

The runtime defaults assume local Ollama access at `http://localhost:11434`.

The main code references:

- `qwen2.5:7b-instruct-q4_0` for generation/judging
- `qwen3-embedding:4b` for embeddings

You should have equivalent Ollama models available before running the full end-to-end agent path.

### 3. Runtime Data

The local runtime creates and uses:

- `data/conversation_agent.sqlite3`

This database stores conversation state, turns, audit events, traces, model versions, compliance examples, and demo borrower profiles.

## Running The Codebase

### Localhost App
The checked-in `requirements.txt` is only the lightweight base layer for the local app and tests.

For the full runtime and experiments, you will also need some or all of:

- `torch` for the BiLSTM classifier and training scripts
- `fasttext-wheel` for the optional pretrained FastText intent runs
- `mlx-lm[train]` for local LoRA training on Apple Silicon
- a local `ollama` server for micro-state inference, compliance judging, and response generation

Recommended additions:

```bash
.venv/bin/python -m pip install "torch>=2.0.0"
.venv/bin/python -m pip install fasttext-wheel
.venv/bin/python -m pip install "mlx-lm[train]"
```

### 2. Local Ollama Models

The runtime defaults assume local Ollama access at `http://localhost:11434`.

The main code references:

- `qwen2.5:7b-instruct-q4_0` for generation/judging
- `qwen3-embedding:4b` for embeddings

You should have equivalent Ollama models available before running the full end-to-end agent path.

### 3. Runtime Data

The local runtime creates and uses:

- `data/conversation_agent.sqlite3`

This database stores conversation state, turns, audit events, traces, model versions, compliance examples, and demo borrower profiles.

## Running The Codebase

### Localhost App

```bash
.venv/bin/python run_localhost.py
```

Then open:
Then open:

- `http://127.0.0.1:8000`
- `http://127.0.0.1:8000`

The UI exposes:

- a chat surface for borrower/agent turns
- a sidebar with searchable conversation history, state badges, last-message previews, and new-chat creation
- execution-flow history
- trace-step details
- evaluation-style history and violations
- model versions and model-update history

### API Endpoints

- `GET /`
The UI exposes:

- a chat surface for borrower/agent turns
- a sidebar with searchable conversation history, state badges, last-message previews, and new-chat creation
- execution-flow history
- trace-step details
- evaluation-style history and violations
- model versions and model-update history

### API Endpoints

- `GET /`
- `GET /api/health`
- `GET /api/conversations`
- `GET /api/conversations/history`
- `GET /api/state?conversation_id=<id>`
- `GET /api/conversations/history`
- `GET /api/state?conversation_id=<id>`
- `POST /api/chat`
- `POST /api/reset`

### Tests

```bash
.venv/bin/python -m pytest
```

The current suite covers deterministic state logic, persistence/audit, compliance, policy, NLP inference helpers, orchestrator integration, Ollama client behavior, micro-state math, and response-regeneration guardrails.

## How To Use This Repository

### For Product / Runtime Work

Start in these files:
### Tests

```bash
.venv/bin/python -m pytest
```

The current suite covers deterministic state logic, persistence/audit, compliance, policy, NLP inference helpers, orchestrator integration, Ollama client behavior, micro-state math, and response-regeneration guardrails.

## How To Use This Repository

### For Product / Runtime Work

Start in these files:

- [`src/local_runtime/orchestrator_runtime.py`](src/local_runtime/orchestrator_runtime.py)
- [`src/orchestrator/conversation_orchestrator.py`](src/orchestrator/conversation_orchestrator.py)
- [`src/policy/policy_engine.py`](src/policy/policy_engine.py)
- [`src/compliance/compliance_engine.py`](src/compliance/compliance_engine.py)
- [`src/nlp/response_generator.py`](src/nlp/response_generator.py)

Use the localhost UI when you want to inspect state transitions and traces without integrating a real WhatsApp transport.

### For Model / Experiment Work

Start in:

- [`experiments/README.md`](experiments/README.md)
- [`experiments/fine_tuning/README.md`](experiments/fine_tuning/README.md)
- [`experiments/bilstm_intent/README.md`](experiments/bilstm_intent/README.md)
- [`experiments/datasets/README.md`](experiments/datasets/README.md)

The scripts in `experiments/scripts/` are the authoritative entrypoints for dataset building, scoring, training, and export.

## Experiments And Results

This repository includes both experiment code and stored outputs. The summaries below are based on checked-in artifacts in `experiments/outputs/`.

### 1. BiLSTM Borrower Intent Classification

Goal:

- replace the LLM-backed borrower intent classification call with a lightweight supervised classifier while preserving the `ClassificationResult` contract

Key artifacts:

- dataset: `experiments/datasets/borrower_intent_bilstm_seed.jsonl`
- trainer: `experiments/scripts/train_bilstm_intent_classifier.py`
- runtime integration: [`src/nlp/classification_engine.py`](src/nlp/classification_engine.py)
- production artifact directory: `experiments/outputs/bilstm_intent/`

Dataset notes:

- 5,583 total rows
- 5,542 weakly labeled production-derived rows
- 41 hand-crafted seed rows
- multilingual coverage across English, Hinglish, and romanized Hindi

#### Full BiLSTM Run

Stored results in `experiments/outputs/bilstm_intent/bilstm_intent_metrics.json` show:

- test accuracy: `0.9420`
- test macro F1: `0.9267`
- escalation recall (`refuses`, `disputes`, `hardship`): `0.9881`
- resolution recall (`wants_settlement`, `wants_closure`): `0.9277`
- latency: `p50 2.30 ms`, `p95 4.00 ms`

This is the strongest experiment result in the repo and materially outperforms the stored lexical and majority baselines.

#### Smoke Run Without FastText

Stored results in `experiments/outputs/bilstm_intent_smoke/bilstm_intent_metrics.json`:

- test accuracy: `0.7048`
- test macro F1: `0.7149`
- escalation recall: `0.9545`
- latency: `p50 3.45 ms`, `p95 5.71 ms`

This looks like a useful early proof-of-concept, but not a production-quality final model.

#### Smoke Run With FastText

Stored results in `experiments/outputs/bilstm_intent_fasttext_smoke/bilstm_intent_metrics.json`:

- test accuracy: `0.7728`
- test macro F1: `0.7488`
- escalation recall: `0.9394`
- latency: `p50 14.10 ms`, `p95 25.03 ms`

Relative to the random-embedding smoke run, FastText improved overall classification quality but increased inference latency.

#### Takeaway

The BiLSTM path appears to have worked well. The full run cleared the acceptance targets described in `experiments/bilstm_intent/README.md` for macro F1, escalation recall, combined settlement/closure recall, and p95 local CPU latency.

### 2. Compliance Projection Head

Goal:

- learn a projection head over embeddings for semantic compliance detection across `dnc`, `legal_threat`, `abuse`, `severe_hardship`, and `none`

Key artifacts:

- dataset: `experiments/datasets/compliance_projection_head_dataset.jsonl`
- trainer: `experiments/scripts/train_compliance_projection_head.py`
- outputs:
  - `experiments/outputs/compliance_projection_head.json`
  - `experiments/outputs/compliance_projection_head_metrics.json`

Stored validation results:

- validation accuracy: `0.975`
- validation macro F1: `0.9750`
- `none` false-positive rate: `0.0`

Interpretation:

- this experiment looks promising on its small seed dataset
- the main limitation is scale: the dataset is only 80 rows total, so the result is encouraging but should not be treated as final production evidence

### 3. Micro-State Threshold Scoring

Goal:

- test whether local LLM scoring aligns with the policy thresholds used for borrower micro-state decisions

Key artifacts:

- dataset: `experiments/datasets/micro_state_threshold_dataset.jsonl`
- scorer: `experiments/scripts/score_micro_state_threshold_dataset.py`
- output: `experiments/outputs/micro_state_threshold_scores_qwen3.5-4b-q8_0.jsonl`

Dataset notes:

- 144 conversation examples
- 9 policy parameters
- English, Hinglish, and romanized Hindi coverage
- output file stores raw per-conversation scores, not a precomputed summary

Using the checked-in thresholds from [`src/policy/policy_engine.py`](src/policy/policy_engine.py), the raw output suggests:

- strong alignment for `hardship_atp`: `1.000` accuracy in the stored sample
- strong alignment for `closure_atp` and `low_trust`: `0.938` accuracy each
- usable but imperfect alignment for `settlement_atp`, `settlement_wtp`, and `refusal_wtp`
- weak recall for `high_trust`, `hostile_cooperation`, and `willing_commitment`

Important pattern:

- the stored run produced effectively no false positives at the chosen thresholds
- the main failure mode was false negatives, meaning the model often scored too conservatively on some parameters

Takeaway:

- the micro-state scoring concept is partially validated
- some thresholds or prompts still need tuning before this path should be treated as fully reliable for trust/commitment-style decisions
- the runtime thresholds have since been revised in response to this stored run:
  `settlement_wtp` moved from `0.40` to `0.25`,
  `refusal_wtp` from `0.60` to `0.50`,
  `low_trust` from `0.45` to `0.25`,
  and `willing_commitment` from `0.40` to `0.25`
- `hardship_atp`, `hostile_cooperation`, and `high_trust` were left unchanged because the stored run did not justify more aggressive changes there

### 4. Qwen2.5 7B Agent And Judge Fine-Tuning

Goal:

- fine-tune separate Qwen2.5 7B LoRA adapters for:
  - the agent path
  - the judge/evaluator path

Key artifacts:

- configs:
  - `experiments/configs/qwen2.5_7b_agent_lora.yaml`
  - `experiments/configs/qwen2.5_7b_judge_lora.yaml`
- training/export scripts in `experiments/scripts/`
- output directories:
  - `experiments/outputs/qwen2.5-7b-agent-debt-v0.1/`
  - `experiments/outputs/qwen2.5-7b-judge-debt-v0.1/`

What is present in the repo:

- SFT datasets
- MLX adapter checkpoints
- merged model artifacts
- Ollama export artifacts

What is not currently checked in:

- a final summarized evaluation report for agent vs baseline
- a final summarized evaluation report for judge vs baseline

Takeaway:

- the fine-tuning pipeline appears to have been executed through training and export
- the repository does not currently include final evaluation metrics comparable to the BiLSTM and compliance experiments, so this README draft should treat the fine-tuning track as completed infrastructure plus artifacts, but not yet fully documented results

## Main Entry Points

- `run_localhost.py`: launch the local app
- [`src/local_runtime/web_app.py`](src/local_runtime/web_app.py): FastAPI app
- [`src/local_runtime/orchestrator_runtime.py`](src/local_runtime/orchestrator_runtime.py): runtime composition root
- [`src/orchestrator/conversation_orchestrator.py`](src/orchestrator/conversation_orchestrator.py): end-to-end turn processing
- `experiments/scripts/train_bilstm_intent_classifier.py`: intent model training
- `experiments/scripts/train_compliance_projection_head.py`: compliance projection-head training
- `experiments/scripts/train_qwen25_mlx_lora.py`: Qwen LoRA training

## Improvement Iterations for the Agent

Due to the size and complexity of the problem as well as the time constraint for submissions, this is an intentional yet functional first iteration. This setup can be improved in the following ways which would contribute meaningfully towards natural conversaiton flow:

- continual embedding set improvement by using real-life examples in a max-information-gain setting
- controlled fine-tuning of the Agent and Judge to better represent real-life scenarios
- continual learning framework for the Agent and Judge post deployment
- negotiation and settlement SOPs for the agent to use for managing negotiation micro-states better
- contrastive learning setup to separate negotiation micro-states from the full-payment state
- improved state-transition constraints for more natural conversation flow
