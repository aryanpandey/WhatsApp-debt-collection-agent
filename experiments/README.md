# Experiments

Use this folder for exploratory scripts, notebooks, prompts, and run outputs that are not part of the production application or test suite.

Suggested structure:

- `scripts/` for one-off experiment runners.
- `notebooks/` for ad hoc analysis.
- `outputs/` for generated results that should usually stay out of git.
- `datasets/` for labeled experiment data and schema notes.

The micro-state threshold workflow now uses a hand-curated 144-row conversation dataset with English, romanized Hindi, and Hinglish examples, plus a Qwen scoring script that appends each completed result immediately and resumes from the last stored conversation on restart. Use `--overwrite` only when you want to rerun from scratch.

Keep experiment dependencies and assumptions documented close to the experiment that needs them.

## Compliance projection-head experiment

Use `experiments/scripts/train_compliance_projection_head.py` to train the compliance projection head from JSONL data with this schema:

- `text`: message text
- `label`: one of `dnc`, `legal_threat`, `abuse`, `severe_hardship`, `none`

The training script performs a stratified train/validation split, learns a projection head with one-vs-all prototype contrastive updates, and writes both a JSON artifact and validation metrics.
It also accepts `--num-threads` to control independent validation work; the default is `8`.

By default it reads from [`experiments/datasets/compliance_projection_head_dataset.jsonl`](datasets/compliance_projection_head_dataset.jsonl) and writes:

- `experiments/outputs/compliance_projection_head.json`
- `experiments/outputs/compliance_projection_head_metrics.json`
