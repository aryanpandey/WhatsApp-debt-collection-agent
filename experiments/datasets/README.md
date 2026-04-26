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

The seed dataset for the BiLSTM borrower-intent experiment is stored at [`borrower_intent_bilstm_seed.jsonl`](borrower_intent_bilstm_seed.jsonl).

It contains 205 manually drafted sliding-window rows across the seven `BorrowerClassification` labels. Each row has `user_messages`, an ordered list of the 1-3 most recent borrower messages, and `text`, the latest borrower message.

- train: 177 rows
- validation: 14 rows, 2 per label
- test: 14 rows, 2 per label

The training split is slightly weighted toward escalation-sensitive labels:

- `wants_settlement`: 25 train rows
- `wants_closure`: 24 train rows
- `refuses`: 26 train rows
- `disputes`: 26 train rows
- `hardship`: 26 train rows
- `asks_time`: 25 train rows
- `unclear`: 25 train rows

Validate it with:

```bash
.venv/bin/python experiments/scripts/validate_bilstm_intent_dataset.py
```
