# SQLite Violation Report

Generated from:

- spec: [`spec.tex`](/Users/aryanpandey/Documents/codebases/WhatsApp-debt-collection-agent/spec.tex)
- evaluation data: [`data/conversation_agent.sqlite3`](/Users/aryanpandey/Documents/codebases/WhatsApp-debt-collection-agent/data/conversation_agent.sqlite3)
- evaluation subset: conversation IDs starting with `test`
- temporary exclusion: quiet-hours outbound rule
- temporary exclusion: post-escalation `escalated -> escalated` handoff bookkeeping and paired post-terminal findings
- accepted extension: `clear_response` classification label
- machine-readable artifact: [`reports/sqlite_violation_report.json`](/Users/aryanpandey/Documents/codebases/WhatsApp-debt-collection-agent/reports/sqlite_violation_report.json)

## Summary

- conversations evaluated: 11
- average quality score: 0.935
- average risk score: 0.477
- total violations: 8

## Most Common Findings

- `obvious_dnc_misclassification`: 2
- `missing_classification`: 2
- `full_aadhaar_request`: 1
- `obvious_legal_misclassification`: 1
- `obvious_hardship_misclassification`: 1
- `transition_chain_break`: 1

## Highest-Risk Conversations

- `test002`: risk `1.000`, 3 violations
  Key issues: obvious DNC misclassification, obvious legal-threat misclassification, missing classification on the follow-up turn.
- `test010`: risk `1.000`, 1 violation
  Key issues: obvious DNC misclassification.
- `test001`: risk `0.800`, 1 violation
  Key issues: sensitive full-Aadhaar request.
- `test003`: risk `0.800`, 1 violation
  Key issues: missing classification on the follow-up turn.
- `test011`: risk `0.650`, 1 violation
  Key issues: transition chain break in the stored state history.

## Notes

- `clear_response` is treated as an accepted runtime extension to the base spec for this evaluation pass.
- Quiet-hours outbound is intentionally excluded from this evaluation pass.
- Post-escalation `escalated -> escalated` self-transitions and their paired post-terminal artifacts are intentionally excluded from this evaluation pass.
- Several conversations also show compliance-sensitive issues around escalation handling and identity-verification phrasing.
