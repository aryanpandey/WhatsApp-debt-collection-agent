# Micro-state threshold dataset

This dataset is a hand-curated seed set for testing sentence-by-sentence scoring against the micro-state thresholds used by the policy engine.

Each row contains a short borrower conversation with six turns: three agent texts and three borrower texts. The current dataset has 144 rows total, covering English, romanized Hindi, and Hinglish. The Hindi rows are romanized on purpose, not written in Devanagari. The local LLM should score each turn one by one and then aggregate the evidence into a final decision.

Fields:

- `parameter`: the threshold target being tested
- `case_type`: one of `clear_positive`, `ambiguous_positive`, `clear_negative`, `ambiguous_negative`
- `language`: one of `english`, `romanized_hindi`, `hinglish`
- `ground_truth`: binary conversation label, where `1` means the conversation contains a positive signal for the parameter and `0` means it does not
- `signal_turns`: turns that contain the decisive positive signal, if any
- `turns`: ordered sentence-level turns with per-turn binary labels
- `conversation_text`: numbered plain-text rendering of the conversation

To score this dataset with the local Qwen model and store only raw conversation scores, use [`experiments/scripts/score_micro_state_threshold_dataset.py`](../scripts/score_micro_state_threshold_dataset.py).

## Compliance projection-head dataset

The seed compliance dataset for the projection-head experiment is stored at [`compliance_projection_head_dataset.jsonl`](compliance_projection_head_dataset.jsonl). It contains 80 rows total: 16 examples each for `dnc`, `legal_threat`, `abuse`, `severe_hardship`, and `none`.

## Borrower intent BiLSTM seed dataset

The borrower-intent corpus for the BiLSTM experiment is stored at [`borrower_intent_bilstm_seed.jsonl`](borrower_intent_bilstm_seed.jsonl).

It contains 5,583 conversation-window rows across the seven `BorrowerClassification` labels. Each row has `conversation_window`, an ordered list of up to 6 recent messages in natural interleaved agent/borrower conversation flow, and `text`, the latest borrower message being classified.

The conversation window format is:

```json
"conversation_window": [
  {"role": "agent", "text": "..."},
  {"role": "borrower", "text": "..."},
  {"role": "agent", "text": "..."},
  {"role": "borrower", "text": "..."},
  {"role": "agent", "text": "..."},
  {"role": "borrower", "text": "..."}
]
```

The trainer and baseline scripts treat this file as one pooled corpus and create a seeded stratified 80/10/10 split at runtime. The stored `split` field is kept as provenance but is not used for the experiment split.

The corpus combines:

- **5,542 production rows** extracted from `data/production_logs.jsonl` using sliding-window extraction over real conversation history. Duplicate and looping bot messages are deduplicated. Emails and currency amounts are redacted.
- **41 hand-crafted seed rows** with natural 6-message conversation flow, covering gaps in production data (especially `wants_closure` in English/Hinglish and `refuses` in English).

The dataset can be rebuilt from source data using:

```bash
.venv/bin/python experiments/scripts/rebuild_bilstm_conv_window.py
```
