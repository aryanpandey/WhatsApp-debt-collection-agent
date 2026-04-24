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
