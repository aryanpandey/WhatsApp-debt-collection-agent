# BiLSTM Borrower Intent Classification Experiment

This experiment replaces the current LLM-backed borrower intent classifier with a supervised BiLSTM classifier while keeping the production contract unchanged:

```text
BorrowerMessage + ConversationContext -> ClassificationResult(label, confidence, rationale)
```

The production integration point is `src/nlp/classification_engine.py`. The experiment should first prove accuracy, latency, and failure behavior offline before any runtime swap.

## Objective

Train a lightweight text classifier that predicts the existing borrower intent labels:

| Id | Label |
| --- | --- |
| 0 | `unclear` |
| 1 | `wants_settlement` |
| 2 | `wants_closure` |
| 3 | `refuses` |
| 4 | `disputes` |
| 5 | `hardship` |
| 6 | `asks_time` |

The model should output a probability distribution over these labels. The top label is converted back into `ClassificationResult`.

## Input Formulation

Use one row per classification target. Each row contains a sliding window of the six most recent conversation messages (up to 3 agent turns and 3 borrower turns) in natural conversation flow, ending with the borrower message being classified.

Minimum feature:

```text
last_6_conversation_messages
```

Preferred feature:

```text
[state=<spec_state>] [agent_1] <text> [borrower_2] <text> [agent_3] <text> [borrower_4] <text> [agent_5] <text> [borrower_6] <text>
```

The preferred form preserves the interleaved agent/borrower conversation flow while still matching the current LLM prompt's use of active spec state. Including agent messages gives the model context about what the borrower is responding to, which is critical for distinguishing ambiguous intents.

Do not include account amount, borrower id, phone number, or full conversation history. Keeping the input to the most recent 6-message window makes the result manageable while providing sufficient conversational context.

## Dataset Schema

Store examples as JSONL:

```json
{"id":"intent-manual-0001","conversation_window":[{"role":"agent","text":"Your account shows a pending amount. How would you like to resolve this?"},{"role":"borrower","text":"I can pay but not today"},{"role":"agent","text":"I understand. When do you think you can make the payment?"},{"role":"borrower","text":"Salary comes next week"},{"role":"agent","text":"Would you like me to note that down as your payment timeline?"},{"role":"borrower","text":"Give me time till Friday"}],"text":"Give me time till Friday","spec_state":"amount_sent","label":"asks_time","language":"english","source":"manual_window_seed"}
```

Required fields:

- `id`: stable row id.
- `conversation_window`: ordered list of up to 6 recent messages (3 agent + 3 borrower), each as `{"role": "agent"|"borrower", "text": "..."}`. Messages are in chronological order and end with the borrower message being classified.
- `text`: latest borrower message being classified. Must match the final borrower message in `conversation_window`.
- `spec_state`: one of the `SpecState` values.
- `label`: one of the seven `BorrowerClassification` labels.

Recommended fields:

- `language`: `english`, `hinglish`, `romanized_hindi`, `hindi`, or another observed value.
- `source`: `manual_window_seed`, `production_log_bot_classification_high`, `production_log_bot_classification_medium`, or `production_log_context_inferred`.
- `conversation_id`: optional, used only for split grouping.
- `turn`: optional, the turn number in the original conversation.
- `notes`: optional annotation notes for ambiguous examples.

Implemented seed dataset:

```text
experiments/datasets/borrower_intent_bilstm_seed.jsonl
```

It is treated as one pooled corpus at training time. The trainer ignores any stored row-level `split` values and creates a seeded stratified 80/10/10 split from the full dataset at runtime.

The corpus combines hand-curated rows with weakly labeled production-log rows from `data/production_logs.jsonl`. Obvious emails and currency amounts are redacted during import.

Current corpus size:

- total rows: `5,583`
- production log rows: `5,542` (extracted from `data/production_logs.jsonl` with deduplication)
- hand-crafted seed rows: `41` (covering gaps in production data, especially `wants_closure` and `refuses`)

Runtime split targets:

- train: `80%`
- validation: `10%`
- test: `10%`

The weak labels improve volume, but they also inherit the current classifier's bias. Use them for training expansion, not as ground-truth evaluation.

Target production-scale paths:

```text
experiments/datasets/borrower_intent_bilstm_train.jsonl
experiments/datasets/borrower_intent_bilstm_val.jsonl
experiments/datasets/borrower_intent_bilstm_test.jsonl
```

## Data Collection Plan

Build the dataset in three passes:

1. Manual seed set

   Create 40-60 examples per label across English, Hinglish, and romanized Hindi. Include short replies, noisy spelling, and mixed-language debt-collection phrasing.

2. Weak-label expansion

   Run the existing LLM classifier over historical inbound borrower messages and keep examples where the model returns `high` confidence. Sample uncertain and class-boundary examples for manual review instead of trusting them directly.

3. Hard-negative review

   Add examples that distinguish commonly confused labels:

   - `hardship` vs `asks_time`
   - `refuses` vs `disputes`
   - `wants_settlement` vs `wants_closure`
   - `unclear` vs identity-verification details

Avoid row-level random splits if multiple messages come from the same conversation. Split by `conversation_id` when available.

## Model Architecture

Baseline BiLSTM:

```text
normalized text
-> tokenizer
-> token ids
-> embedding layer (random or pretrained FastText)
-> bidirectional LSTM
-> max/mean pooling over sequence outputs
-> dropout
-> linear classification head
-> softmax over 7 labels
```

### Pretrained Embeddings (FastText)

The training script supports optional pretrained FastText embeddings via
`--fasttext-model <path>`.  When provided, the embedding layer is
initialised with FastText vectors instead of random weights.  This gives
the model rich semantic representations from the start — especially
valuable for our multilingual corpus (English, Hindi, Hinglish,
romanized Hindi) because FastText decomposes unknown words into character
n-grams and still produces meaningful vectors.

The recommended model is the Hindi Common Crawl model (`cc.hi.300.bin`),
which handles Hinglish and common English terms well.  Download it once:

```bash
mkdir -p experiments/embeddings
curl -L -o experiments/embeddings/cc.hi.300.bin.gz \
  "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.hi.300.bin.gz"
gunzip experiments/embeddings/cc.hi.300.bin.gz
```

The `experiments/embeddings/` directory is git-ignored.

Initial hyperparameters:

| Parameter | Value |
| --- | --- |
| Vocabulary size | 12k-20k tokens |
| Max sequence length | 192 tokens |
| Embedding dim | 300 (FastText) / 128 (random) |
| LSTM hidden dim | 128-256 |
| LSTM layers | 1 |
| Bidirectional | yes |
| Dropout | 0.2-0.4 |
| Batch size | 32-64 |
| Optimizer | AdamW |
| Learning rate | `1e-3` |
| Epochs | 20-200 max with early stopping |
| Loss | weighted cross entropy |

Use class weights because `unclear`, `asks_time`, and `hardship` are likely to be imbalanced in real data.

## Text Normalization

Use conservative normalization:

- lowercase text
- trim repeated whitespace
- preserve digits
- preserve romanized Hindi/Hinglish words
- preserve negations such as `not`, `nahi`, `mat`, `never`
- do not remove stopwords in the first experiment

The tokenizer artifact must be saved with the model. Runtime inference must use the exact same tokenizer and label map.

## Confidence Mapping

Convert max softmax probability to existing confidence labels:

| Max Probability | Confidence |
| --- | --- |
| `>= 0.75` | `high` |
| `>= 0.45` and `< 0.75` | `medium` |
| `< 0.45` | `low` |

Treat low confidence as operationally important: if the top label is not `unclear` but confidence is `low`, compare whether policy should receive the top label or force `unclear`. The first offline evaluation should report both variants.

## Evaluation Protocol

Primary metrics:

- macro F1 across all seven labels
- per-label precision, recall, F1
- confusion matrix
- escalation recall for `refuses`, `disputes`, and `hardship`

Secondary metrics:

- calibration by confidence bucket
- inference latency p50 and p95
- model size on disk
- disagreement rate against the current LLM classifier

Minimum acceptance targets for a production candidate:

| Metric | Target |
| --- | --- |
| Macro F1 | `>= 0.82` on test |
| Escalation recall | `>= 0.95` for `refuses`/`disputes`/`hardship` combined |
| `wants_settlement` + `wants_closure` recall | `>= 0.90` combined |
| p95 inference latency | `< 30 ms` on local CPU |

Escalation recall is more important than overall accuracy because false negatives on refusal, dispute, and hardship can drive unsafe automated follow-up.

## Baselines

Compare against:

1. Current LLM classifier

   Run `ClassificationEngine` with the current Ollama Qwen model on the same test split.

2. Simple lexical baseline

   Use keyword rules for obvious settlement, refusal, dispute, hardship, and time-request phrases. This confirms the BiLSTM beats a cheap deterministic baseline.

3. Majority-class baseline

   Useful only as a sanity check.

## Error Analysis

For each evaluation run, save:

```text
experiments/outputs/bilstm_intent_metrics.json
experiments/outputs/bilstm_intent_confusion_matrix.json
experiments/outputs/bilstm_intent_errors.jsonl
```

Each error row should include:

- `id`
- `text`
- `user_messages`
- `spec_state`
- `gold_label`
- `predicted_label`
- `confidence`
- `probabilities`
- `language`
- `source`

Manually review at least the top 50 high-confidence wrong predictions and all false negatives for escalation labels.

## Runtime Integration Design

Keep the existing classifier boundary by adding a new implementation behind the same method:

```python
class BiLSTMClassificationEngine:
    def classify(self, message: BorrowerMessage, context: ConversationContext) -> ClassificationResult:
        ...
```

The orchestrator should not need to change because it already depends on a classifier object with `classify(message, context)`.

Expected model artifact:

```text
experiments/outputs/bilstm_intent/model.pt
experiments/outputs/bilstm_intent/tokenizer.json
experiments/outputs/bilstm_intent/label_map.json
experiments/outputs/bilstm_intent/config.json
```

If promoted to production, copy or register the artifact under a stable model path and add the model version to the local model registry as `classification_model`.

## Experiment Steps

1. Validate the seed JSONL dataset:

   ```bash
   .venv/bin/python experiments/scripts/validate_bilstm_intent_dataset.py
   ```

2. Run a smoke training pass:

   ```bash
   .venv/bin/python experiments/scripts/train_bilstm_intent_classifier.py \
     --epochs 2 \
     --patience 2 \
     --batch-size 16 \
     --hidden-dim 64 \
     --embedding-dim 64 \
     --output-dir experiments/outputs/bilstm_intent_smoke
   ```

3. Run the full local corpus experiment (with pretrained FastText embeddings):

   ```bash
   .venv/bin/python experiments/scripts/train_bilstm_intent_classifier.py \
     --fasttext-model experiments/embeddings/cc.hi.300.bin \
     --output-dir experiments/outputs/bilstm_intent_fasttext \
     --epochs 200 --patience 30 --batch-size 64 \
     --hidden-dim 256 --learning-rate 1e-3 --dropout 0.3
   ```

   Or without pretrained embeddings (random init):

   ```bash
   .venv/bin/python experiments/scripts/train_bilstm_intent_classifier.py
   ```

4. Evaluate against the held-out test split produced by the runtime stratified split.
5. Score the existing LLM baseline on the same test split when local Ollama is running:

   ```bash
   .venv/bin/python experiments/scripts/score_llm_intent_baseline.py
   ```

6. Review confusion matrix and escalation false negatives.
7. Decide whether to add more data, tune thresholds, or build runtime integration.

The training script currently writes:

```text
experiments/outputs/bilstm_intent/model.pt
experiments/outputs/bilstm_intent/tokenizer.json
experiments/outputs/bilstm_intent/label_map.json
experiments/outputs/bilstm_intent/config.json
experiments/outputs/bilstm_intent/bilstm_intent_metrics.json
experiments/outputs/bilstm_intent/bilstm_intent_confusion_matrix.json
experiments/outputs/bilstm_intent/bilstm_intent_errors.jsonl
experiments/outputs/bilstm_intent/bilstm_intent_predictions.jsonl
```

The LLM baseline scorer writes:

```text
experiments/outputs/bilstm_intent/llm_baseline_predictions.jsonl
experiments/outputs/bilstm_intent/llm_baseline_metrics.json
```

The seed rows are intentionally small relative to the imported corpus and should be treated as development data, not a production-quality benchmark.

## Open Questions

- Should low-confidence non-`unclear` predictions be forced to `unclear` before policy?
- Should `asks_time` become policy-relevant, or should it remain only a logged classification?
- How much Hinglish and romanized Hindi traffic exists in historical inbound messages?
- Is `hardship` as an intent label overlapping too much with compliance severe-hardship detection?
