# WhatsApp Debt Collection Agent

A WhatsApp-style debt-collection conversational agent: it negotiates with overdue-loan borrowers toward a payment commitment under strict compliance, timing, and amount rules.

This repository contains two generations of the system:

| | Where | Stack | Status |
|---|---|---|---|
| **Revamped agent** | [`web/`](web/) | Next.js / TypeScript, 5-state tool-using state machine | **Current** |
| **Legacy system** | repo root (`src/`, `eval_takehome.py`, …) | Python / FastAPI, 11-state spec machine | Legacy (kept runnable) |

---

## The revamped agent (`web/`)

The current system is a **5-state, tool-using state machine**. Each state defines four things: **State Behaviour** (how the agent acts), **Behavioural Variance** (recursive negotiation/probe ladders with loop limits), **Messaging Style** (tonality and message length per borrower profile), and a **per-state tool allowlist**.

- **States**: `intent_discovery` and `hardship_understanding` (an LLM routing call picks the entry state on the first borrower message), `negotiation`, `commitment`, `resolution`. Global exit hints (legal threat, DNC, abuse, "already paid", severe hardship) break any ladder from any state; `resolution` dispositions are `paid_closed` / `escalated` / `dormant` (with wake-up).
- **Negotiation**: settlement options come from the customer's loan record via tools — the borrower is never asked to propose a number — with a deterministic credit-score disclosure gate before any settlement is accepted.
- **Tools**: `get_customer_details`, `get_acceptable_due_date`, `get_borrower_profile`, `calculate_settlement_options`, `record_payment_commitment`, `escalate_to_human`, `schedule_follow_up`.
- **Two run modes**: `agent` (local: full chat UI, BYOK providers — Anthropic/OpenAI/Moonshot — plus a flag-gated local Qwen via Ollama, eval harness, SQLite persistence) and `showcase` (Vercel: read-only curated conversations + metrics rendered from committed JSON; no inference, no secrets).
- **Kept from the legacy system**: timing rules (quiet hours, follow-up spacing, dormancy), amount invariants (floor ≤ POS ≤ TOS), the layered compliance engine (rules → embeddings → LLM judge), the micro-state belief engine, and the deterministic evaluator (ported 1:1 scoring).

Full setup, curation workflow, deployment, and design details: **[`web/README.md`](web/README.md)**.

```bash
cd web && npm install && npm run db:migrate && npm run db:seed && npm run dev
npx vitest run   # 173 tests
```

## The legacy Python system

The original system (a Riverline take-home project) remains in the repo root, untouched and runnable: an 11-state spec state machine with probabilistic micro-state inference, a BiLSTM intent classifier, layered compliance detection, policy-driven strategy selection, SQLite persistence/tracing, a FastAPI localhost UI, and the rule-based `eval_takehome.py` evaluator it shipped with.

- Setup and usage: see the legacy documentation — [`CODEBASE_NAVIGATION.md`](CODEBASE_NAVIGATION.md) walks the Python codebase file by file, and `docs/` (gitignored, local-only) holds the domain glossary, the take-home evaluator writeup, and the original submission guide. Note these describe the Python system, not `web/`.

The experimentation track (`experiments/`: BiLSTM training, compliance projection head, micro-state threshold tuning, Qwen LoRA) and the reasoning/attention-attribution module are also legacy Python-side work.
